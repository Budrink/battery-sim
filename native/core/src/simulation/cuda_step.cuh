// Included after CudaSolver::Impl. This file owns execution order, not laws.
// Every stage is ordered on the default CUDA stream. Split-step budget checks
// and final validation synchronize on the host; retries discard all proposals.
void CudaSolver::Impl::select_solid_step(double time, double cap, double safety,
                                         const RuntimeParameters& runtime) {
    set_step_controls<<<1, 1>>>(step.dt.p, step.hard_dt.p, device_cap(cap));
    // Current/composition use one committed snapshot. The warm start and all
    // electrical diagnostics remain disposable until the same thermal commit.
    const double horizon = std::max(cap, runtime.max_dt_s);
    solve_electrical(time, horizon, runtime.modules);
    if (step.cached_interface_scale != runtime.interface_conductance_scale ||
        step.cached_ambient_scale != runtime.ambient_conductance_scale || step.cached_safety != safety) {
        step.cfl.upload({1e300});
        solid.external_cfl.upload({1e300});
        if (solid.has_spatial)
            cfl_kernel<<<blocks(solid.volumes.n), 128>>>(
                solid.volumes.n, solid.volumes.p, solid.links.p, solid.offsets.p, solid.adjacency.p,
                solid.materials.p, runtime, safety, step.cfl.p, gas.volume_patches->view(), gas.patches.p,
                solid.external_cfl.p);
        if (solid.has_isothermal)
            isothermal_cfl_kernel<<<scenario.cells.size(), 128>>>(
                solid.volumes.p, solid.links.p, solid.object_offsets.p, solid.offsets.p, solid.adjacency.p,
                solid.materials.p, runtime, safety, step.cfl.p);
        step.cached_interface_scale = runtime.interface_conductance_scale;
        step.cached_ambient_scale = runtime.ambient_conductance_scale;
        step.cached_safety = safety;
        solid.curved_heat_transport = std::any_of(
            scenario.cells.begin(), scenario.cells.end(),
            [](const auto& cell) { return bool(cell.control_volumes); });
        check(cudaMemcpy(&solid.thermal_step_limit, step.cfl.p, sizeof(double), cudaMemcpyDeviceToHost),
              "local thermal accuracy interval");
        if (gas.compartments_a.n > 0 && scenario.gas_model.coupled_transport_interval_s > 0.) {
            double ext = 1e300;
            check(cudaMemcpy(&ext, solid.external_cfl.p, sizeof(double), cudaMemcpyDeviceToHost),
                  "external thermal accuracy interval");
            const double coupled_cap = std::min(ext, scenario.gas_model.coupled_transport_interval_s);
            if (coupled_cap > solid.thermal_step_limit)
                solid.external_cfl.upload({coupled_cap});
        }
    }
    // Coupled gas subcycling up to coupled_transport_interval_s (exact solid
    // substeps inside heat_sweep_kernel, preserving the gas coupling window).
    const bool coupled_heat_subcycle =
        gas.compartments_a.n > 0 && solid.thermal_mc &&
        scenario.gas_model.coupled_transport_interval_s > solid.thermal_step_limit * (1. + 1e-12);
    const bool independent_heat_clock = gas.compartments_a.n == 0 || coupled_heat_subcycle;
    solid.local_heat_transport =
        solid.thermal_mc ||
        (independent_heat_clock && solid.curved_heat_transport && cap > solid.thermal_step_limit * (1. + 1e-12));
    if (solid.local_heat_transport)
        initialize_heat_colors();
    if (solid.shared_short_ids->n)
        shared_short_reserve_kernel<<<solid.shared_short_ids->n, 128>>>(
            solid.shared_short_ids->p, solid.object_offsets.p, solid.state_a.p,
            solid.shared_short_reserve->p, solid.materials.p, horizon, runtime, device_time(time));
    stability_kernel<<<blocks(solid.volumes.n), 128>>>(
        solid.volumes.n, solid.state_a.p, solid.volumes.p, solid.materials.p, runtime,
        solid.local_heat_transport && independent_heat_clock ? solid.external_cfl.p : step.cfl.p, step.dt.p,
        device_time(time), safety, gas.volume_patches->view(), gas.patches.p, gas.conductance.p,
        electrical.power.p, electrical.state_a.p, horizon, step.hard_dt.p, solid.shared_short_reserve->p);
}

void CudaSolver::Impl::apply_step_floor(double cap) {
    const double floor = scenario.settings.minimum_dt_s;
    select_step_controls<<<1, 1>>>(step.dt.p, step.hard_dt.p, cap, floor,
                                   mechanics.fracture_active ? mechanics.fracture_active->p : nullptr,
                                   step.selection.p);
    check(cudaMemcpy(&step.selected, step.selection.p, sizeof(step.selected), cudaMemcpyDeviceToHost),
          "step selection completion");
    if (!(step.selected.duration > 0.))
        throw std::runtime_error(
            "Explicit conduction requires dt below minimum_dt_s; refusing unsafe floor or microsteps");
    step.profiling.coarse_floor_activations += step.selected.floor_activated;
}

void CudaSolver::Impl::propose_gas_transport(double time) {
    if (gas.channels.n)
        gas_channel_kernel<<<work_blocks(gas.channels.n), step.work_threads>>>(
            gas.channels.n, gas.channels.p, gas.channel_state.p, gas.channel_next.p, gas.compartments_a.p,
            solid.macro_cells.p, scenario.gas_model, device_time(time), gas.config.p,
            gas.channels_rows->view(), gas.channel_mass_cap.p, solid.state_a.p, solid.volumes.p,
            solid.materials.p, mechanical_pressure());
    if (gas.patches.n)
        gas_contact_kernel<<<work_blocks(gas.patches.n), step.work_threads>>>(
            gas.patches.n, gas.patches.p, gas.compartments_a.p, solid.state_a.p, gas.flux.p,
            gas.conductance.p, scenario.gas_model.coupled_gas_films);
    if (gas.aperture_patch_ids->n)
        aperture_flux_kernel<<<work_blocks(gas.aperture_patch_ids->n), step.work_threads>>>(
            gas.aperture_patch_ids->n, gas.aperture_patch_ids->p, gas.patches.p, gas.channels.p,
            gas.channel_next.p, mechanics.shell_damage->p, gas.compartments_a.p, solid.state_a.p,
            scenario.gas_model, gas.flux.p, gas.conductance.p);
}

void CudaSolver::Impl::select_gas_step(double time, double safety, const RuntimeParameters& runtime) {
    if (gas.compartments_a.n)
        gas_limit_kernel<<<blocks(gas.compartments_a.n), 128>>>(
            gas.compartments_a.n, gas.compartments_a.p, gas.channels_rows->view(), gas.channels.p,
            gas.channel_next.p, gas.patches_rows->view(), gas.conductance.p, gas.flux.p,
            gas.sources_rows->view(), solid.volumes.p, solid.materials.p, solid.state_a.p,
            scenario.gas_model, step.dt.p, runtime, safety, gas.config.p, gas.channel_mass_cap.p, nullptr,
            false, device_time(time), runtime.max_dt_s);
}

void CudaSolver::Impl::propose_local_chemistry(double time, const RuntimeParameters& runtime) {
    if (electrical.circuit_branches && electrical.has_rc_drive && runtime.modules.rc_relaxation)
        circuit_step_kernel<<<1, 1>>>(scenario.electrical_circuit.nodes, electrical.circuit_branches->p,
                                      int(electrical.circuit_branches->n), electrical.circuit_r->p,
                                      electrical.circuit_emf->p, electrical.circuit_matrix->p,
                                      electrical.circuit_rhs->p, electrical.circuit_i->p,
                                      electrical.circuit_v->p, electrical.circuit_voltage->p,
                                      solid.materials.p, electrical.state_a.p, electrical.state_b.p,
                                      solid.macro_cells.p, step.dt.p, runtime.modules);
    if (electrical.objects.n)
        electrical_interval_kernel<<<blocks(electrical.objects.n), 128>>>(
            electrical.objects.n, electrical.objects.p, electrical.state_a.p, electrical.state_b.p,
            solid.materials.p, step.dt.p, device_time(time), runtime.modules);
    if (solid.conversion_ids->n) {
        if (solid.shared_short_ids->n)
            shared_short_kernel<true><<<solid.shared_short_ids->n, 128>>>(
                solid.shared_short_ids->p, solid.object_offsets.p, solid.volumes.p, solid.materials.p,
                solid.state_a.p, solid.local_state.p, solid.local_heat.p, step.dt.p, runtime,
                device_time(time), electrical.state_b.p);
        source_kernel<true><<<work_blocks(solid.conversion_ids->n), step.work_threads>>>(
            solid.conversion_ids->n, solid.conversion_ids->p, solid.volumes.p, solid.materials.p,
            solid.state_a.p, solid.local_state.p, solid.local_heat.p, solid.source_transfer.p, runtime,
            device_time(time), step.dt.p, electrical.power.p, electrical.state_b.p, electrical.state_a.p);
        if (solid.shared_short_ids->n)
            shared_short_kernel<false><<<solid.shared_short_ids->n, 128>>>(
                solid.shared_short_ids->p, solid.object_offsets.p, solid.volumes.p, solid.materials.p,
                solid.state_a.p, solid.local_state.p, solid.local_heat.p, step.dt.p, runtime,
                device_time(time), electrical.state_b.p);
    }
    if (solid.legacy_ids->n)
        source_kernel<false><<<work_blocks(solid.legacy_ids->n), step.work_threads>>>(
            solid.legacy_ids->n, solid.legacy_ids->p, solid.volumes.p, solid.materials.p, solid.state_a.p,
            solid.local_state.p, solid.local_heat.p, solid.source_transfer.p, runtime, device_time(time),
            step.dt.p, electrical.power.p, electrical.state_b.p, electrical.state_a.p);
}

void CudaSolver::Impl::propose_processes(double time, const RuntimeParameters& runtime) {
    propose_edges(runtime, time);
    propose_local_chemistry(time, runtime);
    if (gas.channels.n)
        gas_transfer_kernel<<<work_blocks(gas.channels.n), step.work_threads>>>(
            gas.channels.n, gas.channels.p, gas.channel_next.p, gas.channel_state.p, gas.channel_next.p,
            gas.compartments_a.p, scenario.gas_model, step.dt.p, gas.channel_mass_cap.p,
            gas.channel_transfer.p);
    if (gas.aperture_patch_ids->n) {
        // Re-evaluate with ACCEPTED, mass-capped flow, not the larger proposal.
        // The conductance can only decrease; previously selected bounds hold.
        aperture_flux_kernel<<<work_blocks(gas.aperture_patch_ids->n), step.work_threads>>>(
            gas.aperture_patch_ids->n, gas.aperture_patch_ids->p, gas.patches.p, gas.channels.p,
            gas.channel_next.p, mechanics.shell_damage->p, gas.compartments_a.p, solid.state_a.p,
            scenario.gas_model, gas.flux.p, gas.conductance.p);
        aperture_account_kernel<<<work_blocks(gas.channels.n), step.work_threads>>>(
            gas.channels.n, gas.aperture_channel_rows->view(), gas.flux.p, gas.channel_state.p,
            gas.channel_next.p, step.dt.p);
    }
    if (gas.compartments_a.n)
        gas_reaction_kernel<<<work_blocks(gas.compartments_a.n), step.work_threads>>>(
            gas.compartments_a.n, gas.compartments_a.p, gas.config.p, gas.channels_rows->view(),
            gas.channels.p, gas.channel_transfer.p, gas.sources_rows->view(), solid.source_transfer.p,
            step.dt.p, gas.reaction.p, false, runtime.modules.gas_combustion);
}

void CudaSolver::Impl::gather_solid_candidate(double time, const RuntimeParameters& runtime) {
    if (solid.has_spatial)
        volume_kernel<<<work_blocks(solid.volumes.n), step.work_threads>>>(
            solid.volumes.n, solid.volumes.p, solid.materials.p, solid.links.p, solid.offsets.p,
            solid.adjacency.p, solid.flux.p, solid.state_a.p, solid.state_b.p, runtime, device_time(time),
            step.dt.p, gas.volume_patches->view(), gas.flux.p, solid.local_state.p, solid.local_heat.p);
    if (solid.has_isothermal)
        isothermal_volume_kernel<<<scenario.cells.size(), 128>>>(
            solid.volumes.p, solid.materials.p, solid.links.p, solid.object_offsets.p, solid.offsets.p,
            solid.adjacency.p, solid.flux.p, solid.state_a.p, solid.state_b.p, runtime, device_time(time),
            step.dt.p, solid.local_state.p, solid.local_heat.p);
    if (solid.local_heat_transport)
        apply_local_heat(time, runtime);
}

void CudaSolver::Impl::gather_candidate(double time, const RuntimeParameters& runtime) {
    gather_solid_candidate(time, runtime);
    if (gas.compartments_a.n)
        gas_advance_kernel<<<work_blocks(gas.compartments_a.n), step.work_threads>>>(
            gas.compartments_a.n, gas.compartments_a.p, gas.compartments_b.p, gas.config.p,
            gas.channels_rows->view(), gas.channels.p, gas.channel_transfer.p, gas.patches_rows->view(),
            gas.flux.p, gas.sources_rows->view(), solid.source_transfer.p, gas.reaction.p,
            scenario.gas_model, step.dt.p);
}

double CudaSolver::Impl::close_and_validate_candidate(double time, const RuntimeParameters& runtime) {
    if (mechanics.fracture_pixels)
        check(cudaMemcpyAsync(mechanics.shell_next->p + solid.volumes.n,
                              mechanics.shell_damage->p + solid.volumes.n,
                              mechanics.fracture_pixels->n * sizeof(ShellDamageState),
                              cudaMemcpyDeviceToDevice),
              "candidate fracture pixels");
    if (gas.channels.n)
        shell_damage_apply_kernel<<<work_blocks(solid.volumes.n), step.work_threads>>>(
            solid.volumes.n, solid.volumes.p, solid.materials.p, solid.state_a.p, solid.state_b.p,
            mechanics.shell_channels_rows->view(), gas.channels.p, gas.channel_next.p,
            mechanics.shell_patches ? mechanics.shell_patches->p : nullptr,
            mechanics.shell_patches ? mechanics.shell_damage->p : nullptr,
            mechanics.shell_patches ? mechanics.shell_next->p : nullptr,
            mechanics.shell_patches ? mechanics.shell_rates->p : nullptr, step.dt.p,
            runtime.runaway_power_scale);
    if (mechanics.shell_patches)
        shell_aperture_kernel<<<work_blocks(gas.channels.n), step.work_threads>>>(
            gas.channels.n, gas.channels.p, solid.object_offsets.p, mechanics.shell_patches->p,
            mechanics.shell_next->p, gas.channel_next.p, device_time(time), step.dt.p);
    if (scenario.gas_model.split_transport)
        equilibrate(solid.state_b.p, gas.compartments_b.p,
                    runtime.modules.solid_runaway ? runtime.runaway_power_scale : 0.);
    check(cudaMemsetAsync(step.result.p, 0, sizeof(StepResult)), "CUDA candidate status reset");
    if (electrical.objects.n)
        electrical_validate_kernel<<<blocks(electrical.objects.n), 128>>>(
            electrical.objects.n, electrical.objects.p, electrical.state_b.p, solid.materials.p, step.dt.p,
            device_time(time), step.result.p, runtime.modules);
    if (gas.channels.n)
        shell_validate_kernel<<<
            work_blocks(std::max(mechanics.shell_patches ? mechanics.shell_next->n : 0, gas.channels.n)),
            step.work_threads>>>(mechanics.shell_patches ? mechanics.shell_next->n : 0,
                                 mechanics.shell_patches ? mechanics.shell_next->p : nullptr, gas.channels.n,
                                 gas.channel_next.p, step.result.p);
    validate_candidate_kernel<<<work_blocks(std::max({solid.volumes.n, gas.compartments_a.n, solid.links.n})),
                                step.work_threads>>>(
        solid.volumes.n, solid.state_b.p, gas.compartments_a.n, gas.compartments_b.p, solid.links.n,
        solid.edge_next.p, step.dt.p, step.result.p);
    if (gas.cuda_gas)
        collect_gas_status<<<1, 1>>>(gas.cuda_gas->device_error(), step.result.p);
    check(cudaGetLastError(), "CUDA candidate launch");
    if (step.capturing_batch)
        return 0.;
    StepResult status{};
    check(cudaMemcpy(&status, step.result.p, sizeof(status), cudaMemcpyDeviceToHost),
          "CUDA candidate completion");
    if (gas.cuda_gas && status.gas_error)
        gas.cuda_gas->check_error(status.gas_error, gas.channel_next.p, step.selected.duration);
    if (!std::isfinite(status.dt) || status.dt <= 0 || status.invalid) {
        std::string details;
        if (status.invalid & 2u) {
            std::vector<GasState> failed;
            gas.compartments_b.download(failed);
            std::ostringstream report;
            report.precision(17);
            report << "; t=" << time << ", dt=" << status.dt;
            int invalid = 0;
            for (std::size_t i = 0; i < failed.size(); ++i) {
                const auto& g = failed[i];
                if (std::isfinite(g.temperature_k) && g.temperature_k > 0 && std::isfinite(g.pressure_pa) &&
                    g.pressure_pa >= 0 && std::isfinite(g.mass_kg) && g.mass_kg > 0 &&
                    std::isfinite(g.energy_j) && std::isfinite(g.chemical_j) && g.chemical_j >= -1e-10 &&
                    std::isfinite(g.oxidizer_kg) && g.oxidizer_kg >= -1e-14 &&
                    g.oxidizer_kg <= g.mass_kg + 1e-14 && std::isfinite(g.vapor_kg) && g.vapor_kg >= 0 &&
                    g.vapor_kg <= g.mass_kg + 1e-14 && std::isfinite(g.latent_j) && g.latent_j >= 0)
                    continue;
                if (invalid++ < 8)
                    report << "; gas[" << i << "]=" << scenario.gas_compartments[i].id
                           << " T=" << g.temperature_k << " P=" << g.pressure_pa << " mass=" << g.mass_kg
                           << " E=" << g.energy_j << " chem=" << g.chemical_j << " O2=" << g.oxidizer_kg
                           << " vapor=" << g.vapor_kg << " latent=" << g.latent_j;
            }
            report << "; invalid_gas_count=" << invalid;
            details = report.str();
        }
        if (status.invalid & 256u) {
            // Failure-only host readout: distinguish a bad physical proposal
            // from an integration error; never clamp heat or waive the guard.
            std::vector<ElectricalState> failed;
            electrical.state_b.download(failed);
            details = "; t=" + std::to_string(time) + ", dt=" + std::to_string(status.dt);
            for (std::size_t i = 0; i < scenario.cells.size(); ++i) {
                const auto& c = scenario.cells[i];
                if (!c.electrical.enabled)
                    continue;
                std::vector<CurrentPoint> current, voltage;
                for (const auto& q : c.current_profile_a)
                    current.push_back({q[0], q[1]});
                for (const auto& q : c.voltage_profile_v)
                    voltage.push_back({q[0], q[1]});
                const CurrentView iv{current.data(), static_cast<int>(current.size())},
                    uv{voltage.data(), static_cast<int>(voltage.size())};
                const double heat =
                    failed[i].resistance_ohm * failed[i].step_i2_a2_s + failed[i].step_polarization_energy_j;
                const double budget =
                    c.electrical.voltage_limited_current
                        ? failed[i].step_work_j -
                              c.electrical.reversible_voltage_floor_v * failed[i].step_charge_c
                        : electrical_dissipative_budget(c.electrical, iv, uv, time, status.dt);
                details += "; " + c.id + ": R=" + std::to_string(failed[i].resistance_ohm) +
                           ", heat_J=" + std::to_string(heat) + ", budget_J=" + std::to_string(budget);
            }
        }
        throw std::runtime_error("Invalid proposed substep (node/gas/edge/shell/channel flags=" +
                                 std::to_string(status.invalid) + ")" + details);
    }
    return status.dt;
}
