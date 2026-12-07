// Included after CudaSolver::Impl. This file owns execution order, not laws.
// Every stage is ordered on the default CUDA stream. Split-step budget checks
// and final validation synchronize on the host; retries discard all proposals.
void CudaSolver::Impl::select_solid_step(double time, double cap, double safety,
                                         const RuntimeParameters& runtime) {
    set_step_controls<<<1, 1>>>(dt.p, hard_dt.p, device_cap(cap));
    // Current/composition use one committed snapshot. The warm start and all
    // electrical diagnostics remain disposable until the same thermal commit.
    const double horizon = std::max(cap, runtime.max_dt_s);
    solve_electrical(time, horizon, runtime.modules);
    if (cached_interface_scale != runtime.interface_conductance_scale ||
        cached_ambient_scale != runtime.ambient_conductance_scale || cached_safety != safety) {
        cfl.upload({1e300});
        external_cfl.upload({1e300});
        if (has_spatial)
            cfl_kernel<<<blocks(volumes.n), 128>>>(volumes.n, volumes.p, links.p, offsets.p, adjacency.p,
                                                   materials.p, runtime, safety, cfl.p,
                                                   volume_patches->view(), gas_patches.p, external_cfl.p);
        if (has_isothermal)
            isothermal_cfl_kernel<<<scenario.cells.size(), 128>>>(volumes.p, links.p, object_offsets.p,
                                                                  offsets.p, adjacency.p, materials.p,
                                                                  runtime, safety, cfl.p);
        cached_interface_scale = runtime.interface_conductance_scale;
        cached_ambient_scale = runtime.ambient_conductance_scale;
        cached_safety = safety;
        curved_heat_transport = std::any_of(scenario.cells.begin(), scenario.cells.end(),
            [](const auto& cell) { return bool(cell.control_volumes); });
        check(cudaMemcpy(&thermal_step_limit, cfl.p, sizeof(double), cudaMemcpyDeviceToHost),
              "local thermal accuracy interval");
        if (gas_a.n > 0 && scenario.gas_model.coupled_transport_interval_s > 0.) {
            double ext = 1e300;
            check(cudaMemcpy(&ext, external_cfl.p, sizeof(double), cudaMemcpyDeviceToHost),
                  "external thermal accuracy interval");
            const double coupled_cap = std::min(ext, scenario.gas_model.coupled_transport_interval_s);
            if (coupled_cap > thermal_step_limit)
                external_cfl.upload({coupled_cap});
        }
    }
    // Coupled gas subcycling up to coupled_transport_interval_s (exact solid
    // substeps inside heat_sweep_kernel, preserving the gas coupling window).
    const bool coupled_heat_subcycle =
        gas_a.n > 0 && thermal_mc && scenario.gas_model.coupled_transport_interval_s > thermal_step_limit * (1. + 1e-12);
    const bool independent_heat_clock = gas_a.n == 0 || coupled_heat_subcycle;
    local_heat_transport = thermal_mc ||
        (independent_heat_clock && curved_heat_transport && cap > thermal_step_limit * (1. + 1e-12));
    if (local_heat_transport) initialize_heat_colors();
    if(shared_short_ids->n)
        shared_short_reserve_kernel<<<shared_short_ids->n,128>>>(shared_short_ids->p,object_offsets.p,
            state_a.p,shared_short_reserve->p,materials.p,horizon,runtime,device_time(time));
    stability_kernel<<<blocks(volumes.n), 128>>>(volumes.n, state_a.p, volumes.p, materials.p, runtime,
                                                 local_heat_transport && independent_heat_clock ? external_cfl.p : cfl.p,
                                                 dt.p, device_time(time), safety, volume_patches->view(), gas_patches.p,
                                                 gas_conductance.p, electrical_power.p, electrical_a.p, horizon, hard_dt.p,
                                                 shared_short_reserve->p);
}
void CudaSolver::Impl::apply_step_floor(double cap) {
    const double floor = scenario.settings.minimum_dt_s;
    select_step_controls<<<1, 1>>>(dt.p, hard_dt.p, cap, floor,
        fracture_active ? fracture_active->p : nullptr, step_selection.p);
    check(cudaMemcpy(&selected_step, step_selection.p, sizeof(selected_step), cudaMemcpyDeviceToHost),
          "step selection completion");
    if (!(selected_step.duration > 0.))
        throw std::runtime_error(
            "Explicit conduction requires dt below minimum_dt_s; refusing unsafe floor or microsteps");
    profiling.coarse_floor_activations += selected_step.floor_activated;
}
void CudaSolver::Impl::propose_gas_transport(double time) {
    if (channels.n)
        gas_channel_kernel<<<work_blocks(channels.n), work_threads>>>(
            channels.n, channels.p, channel_state.p, channel_next.p, gas_a.p, macro_cells.p,
            scenario.gas_model, device_time(time), gas_config.p, gas_channels_rows->view(), channel_mass_cap.p, state_a.p,
            volumes.p, materials.p, mechanical_pressure());
    if (gas_patches.n)
        gas_contact_kernel<<<work_blocks(gas_patches.n), work_threads>>>(
            gas_patches.n, gas_patches.p, gas_a.p, state_a.p, gas_flux.p, gas_conductance.p,
            scenario.gas_model.coupled_gas_films);
    if (aperture_patch_ids->n)
        aperture_flux_kernel<<<work_blocks(aperture_patch_ids->n), work_threads>>>(
            aperture_patch_ids->n, aperture_patch_ids->p, gas_patches.p, channels.p, channel_next.p,
            shell_damage->p, gas_a.p, state_a.p, scenario.gas_model, gas_flux.p, gas_conductance.p);
}
void CudaSolver::Impl::select_gas_step(double time, double safety, const RuntimeParameters& runtime) {
    if (prefix_solid && !prefix_applied)
        leading_shell_limit_kernel<<<blocks(volumes.n), 128>>>(
            volumes.n, shell_patches->p, channels.p, shell_damage->p, gas_a.p, gas_config.p,
            gas_channels_rows->view(), scenario.gas_model, state_a.p, volumes.p, materials.p,
            runtime.damage_rate_scale, dt.p, object_offsets.p, mechanical_pressure());
    if (shell_patches)
        shell_damage_proposal_kernel<<<blocks(volumes.n), 128>>>(
            volumes.n, shell_patches->p, channels.p, state_a.p, shell_damage->p, gas_a.p, shell_rates->p,
            runtime.damage_rate_scale, dt.p, mechanical_pressure());
    if (shell_patches)
        shell_feedback_limit_kernel<<<blocks(channels.n), 128>>>(
            channels.n, channels.p, object_offsets.p, shell_patches->p, shell_damage->p, shell_rates->p,
            gas_a.p, gas_config.p, gas_channels_rows->view(), scenario.gas_model, state_a.p, volumes.p,
            materials.p, dt.p);
    if (shell_work_power)
        shell_work_power_kernel<<<work_blocks(gas_a.n), work_threads>>>(
            gas_a.n, gas_channels_rows->view(), channels.p, object_offsets.p, shell_patches->p,
            shell_damage->p, shell_rates->p, shell_work_power->p);
    if (gas_a.n)
        gas_limit_kernel<<<blocks(gas_a.n), 128>>>(
            gas_a.n, gas_a.p, gas_channels_rows->view(), channels.p, channel_next.p, gas_patches_rows->view(),
            gas_conductance.p, gas_flux.p, gas_sources_rows->view(), volumes.p, materials.p, state_a.p,
            scenario.gas_model, dt.p, runtime, safety, gas_config.p, channel_mass_cap.p,
            shell_work_power ? shell_work_power->p : nullptr, false, device_time(time), runtime.max_dt_s);
}
void CudaSolver::Impl::propose_local_chemistry(double time, const RuntimeParameters& runtime) {
    if (circuit_branches && has_rc_drive && runtime.modules.rc_relaxation)
        circuit_step_kernel<<<1, 1>>>(scenario.electrical_circuit.nodes, circuit_branches->p,
                                      int(circuit_branches->n), circuit_r->p, circuit_emf->p,
                                      circuit_matrix->p, circuit_rhs->p, circuit_i->p, circuit_v->p,
                                      circuit_voltage->p, materials.p, electrical_a.p, electrical_b.p,
                                      macro_cells.p, dt.p, runtime.modules);
    if (electrical_objects.n)
        electrical_interval_kernel<<<blocks(electrical_objects.n), 128>>>(
            electrical_objects.n, electrical_objects.p, electrical_a.p, electrical_b.p, materials.p, dt.p,
            device_time(time), runtime.modules);
    if (conversion_ids->n)
    {
        if(shared_short_ids->n)
            shared_short_kernel<true><<<shared_short_ids->n,128>>>(shared_short_ids->p,object_offsets.p,
                volumes.p,materials.p,state_a.p,local_state.p,local_heat.p,dt.p,runtime,device_time(time),electrical_b.p);
        source_kernel<true><<<work_blocks(conversion_ids->n), work_threads>>>(
            conversion_ids->n, conversion_ids->p, volumes.p, materials.p, state_a.p, local_state.p,
            local_heat.p, source_transfer.p, runtime, device_time(time), dt.p, electrical_power.p,
            electrical_b.p, electrical_a.p);
        if(shared_short_ids->n)
            shared_short_kernel<false><<<shared_short_ids->n,128>>>(shared_short_ids->p,object_offsets.p,
                volumes.p,materials.p,state_a.p,local_state.p,local_heat.p,dt.p,runtime,device_time(time),electrical_b.p);
    }
    if (legacy_ids->n)
        source_kernel<false><<<work_blocks(legacy_ids->n), work_threads>>>(
            legacy_ids->n, legacy_ids->p, volumes.p, materials.p, state_a.p, local_state.p, local_heat.p,
            source_transfer.p, runtime, device_time(time), dt.p, electrical_power.p,
            electrical_b.p, electrical_a.p);
}
void CudaSolver::Impl::propose_processes(double time, const RuntimeParameters& runtime) {
    propose_edges(runtime, time);
    propose_local_chemistry(time, runtime);
    if (channels.n)
        gas_transfer_kernel<<<work_blocks(channels.n), work_threads>>>(
            channels.n, channels.p, channel_next.p, channel_state.p, channel_next.p, gas_a.p,
            scenario.gas_model, dt.p, channel_mass_cap.p, channel_transfer.p);
    if (aperture_patch_ids->n) {
        // Re-evaluate with ACCEPTED, mass-capped flow, not the larger proposal.
        // The conductance can only decrease; previously selected bounds hold.
        aperture_flux_kernel<<<work_blocks(aperture_patch_ids->n), work_threads>>>(
            aperture_patch_ids->n, aperture_patch_ids->p, gas_patches.p, channels.p, channel_next.p,
            shell_damage->p, gas_a.p, state_a.p, scenario.gas_model, gas_flux.p, gas_conductance.p);
        aperture_account_kernel<<<work_blocks(channels.n), work_threads>>>(
            channels.n, aperture_channel_rows->view(), gas_flux.p, channel_state.p, channel_next.p, dt.p);
    }
    if (gas_a.n)
        gas_reaction_kernel<<<work_blocks(gas_a.n), work_threads>>>(
            gas_a.n, gas_a.p, gas_config.p, gas_channels_rows->view(), channels.p, channel_transfer.p,
            gas_sources_rows->view(), source_transfer.p, dt.p, gas_reaction.p, false,
            runtime.modules.gas_combustion);
}
void CudaSolver::Impl::gather_solid_candidate(double time, const RuntimeParameters& runtime) {
    if (has_spatial)
        volume_kernel<<<work_blocks(volumes.n), work_threads>>>(
            volumes.n, volumes.p, materials.p, links.p, offsets.p, adjacency.p, flux.p, state_a.p, state_b.p,
            runtime, device_time(time), dt.p, volume_patches->view(), gas_flux.p, local_state.p, local_heat.p);
    if (has_isothermal)
        isothermal_volume_kernel<<<scenario.cells.size(), 128>>>(
            volumes.p, materials.p, links.p, object_offsets.p, offsets.p, adjacency.p, flux.p, state_a.p,
            state_b.p, runtime, device_time(time), dt.p, local_state.p, local_heat.p);
    if (local_heat_transport)
        apply_local_heat(time, runtime);
}
void CudaSolver::Impl::gather_candidate(double time, const RuntimeParameters& runtime) {
    gather_solid_candidate(time, runtime);
    if (gas_a.n)
        gas_advance_kernel<<<work_blocks(gas_a.n), work_threads>>>(
            gas_a.n, gas_a.p, gas_b.p, gas_config.p, gas_channels_rows->view(), channels.p,
            channel_transfer.p, gas_patches_rows->view(), gas_flux.p, gas_sources_rows->view(),
            source_transfer.p, gas_reaction.p, scenario.gas_model, dt.p);
}
double CudaSolver::Impl::close_and_validate_candidate(double time, const RuntimeParameters& runtime) {
    if (fracture_pixels)
        check(cudaMemcpyAsync(shell_next->p+volumes.n, shell_damage->p+volumes.n,
                              fracture_pixels->n*sizeof(ShellDamageState), cudaMemcpyDeviceToDevice),
              "candidate fracture pixels");
    if (channels.n)
        shell_damage_apply_kernel<<<work_blocks(volumes.n), work_threads>>>(
            volumes.n, volumes.p, materials.p, state_a.p, state_b.p, shell_channels_rows->view(), channels.p,
            channel_next.p, shell_patches ? shell_patches->p : nullptr,
            shell_patches ? shell_damage->p : nullptr, shell_patches ? shell_next->p : nullptr,
            shell_patches ? shell_rates->p : nullptr, dt.p, runtime.runaway_power_scale);
    if (shell_work_power)
        shell_work_apply_kernel<<<work_blocks(gas_a.n), work_threads>>>(
            gas_a.n, gas_channels_rows->view(), channels.p, object_offsets.p, shell_patches->p,
            shell_damage->p, shell_next->p, volumes.p, materials.p, state_a.p, state_b.p, gas_b.p,
            scenario.gas_model, channel_next.p, runtime.runaway_power_scale);
    if (shell_event_pressure_snapshot) {
        check(cudaMemcpyAsync(shell_event_pressure_snapshot->p, gas_b.p, gas_b.n * sizeof(GasState),
                              cudaMemcpyDeviceToDevice),
              "fracture event snapshot");
        shell_event_kernel<<<work_blocks(gas_a.n), work_threads>>>(
            gas_a.n, gas_channels_rows->view(), channels.p, object_offsets.p, shell_patches->p, shell_next->p,
            volumes.p, materials.p, state_b.p, shell_event_pressure_snapshot->p, gas_b.p, scenario.gas_model,
            channel_next.p, runtime.runaway_power_scale, mechanical_pressure());
    }
    if (shell_patches)
        shell_aperture_kernel<<<work_blocks(channels.n), work_threads>>>(
            channels.n, channels.p, object_offsets.p, shell_patches->p, shell_next->p, channel_next.p, device_time(time),
            dt.p);
    if (scenario.gas_model.split_transport)
        equilibrate(state_b.p, gas_b.p, runtime.modules.solid_runaway ? runtime.runaway_power_scale : 0.);
    check(cudaMemsetAsync(result.p, 0, sizeof(StepResult)), "CUDA candidate status reset");
    if (electrical_objects.n)
        electrical_validate_kernel<<<blocks(electrical_objects.n), 128>>>(
            electrical_objects.n, electrical_objects.p, electrical_b.p, materials.p, dt.p, device_time(time),
            result.p, runtime.modules);
    if (channels.n)
        shell_validate_kernel<<<work_blocks(std::max(shell_patches ? shell_next->n : 0, channels.n)),
                                work_threads>>>(shell_patches ? shell_next->n : 0,
                                                shell_patches ? shell_next->p : nullptr, channels.n,
                                                channel_next.p, result.p);
    validate_candidate_kernel<<<work_blocks(std::max({volumes.n, gas_a.n, links.n})), work_threads>>>(
        volumes.n, state_b.p, gas_a.n, gas_b.p, links.n, edge_next.p, dt.p, result.p);
    if (cuda_gas)
        collect_gas_status<<<1, 1>>>(cuda_gas->device_error(), result.p);
    check(cudaGetLastError(), "CUDA candidate launch");
    if (capturing_batch) return 0.;
    StepResult status{};
    check(cudaMemcpy(&status, result.p, sizeof(status), cudaMemcpyDeviceToHost), "CUDA candidate completion");
    if (cuda_gas && status.gas_error)
        cuda_gas->check_error(status.gas_error, channel_next.p, selected_step.duration);
    if (!std::isfinite(status.dt) || status.dt <= 0 || status.invalid) {
        std::string details;
        if (status.invalid & 2u) {
            std::vector<GasState> failed;
            gas_b.download(failed);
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
            electrical_b.download(failed);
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
