// Internal stage implementations. Read mass_step.cuh first for execution order.
// Each stage writes candidate buffers only; the caller owns retry/commit.
bool CudaSolver::Impl::prepare_fracture_candidate(double time, double& cap, double safety, double retry_floor,
                                                  const RuntimeParameters& runtime) {
    propose_gas_transport(time);
    select_solid_step(time, cap, safety, runtime);
    select_gas_step(time, safety, runtime);
    if (mechanics.fracture_active && gas.cuda_gas) {
        const FractureLookahead lookahead{step.dt.p, step.hard_dt.p, cap,
                                          scenario.settings.minimum_dt_s, runtime.damage_rate_scale};
        check(cudaMemsetAsync(mechanics.fracture_active->p, 0, sizeof(int)), "fracture activity reset");
        stochastic_fracture_activity_kernel<<<work_blocks(solid.volumes.n), step.work_threads>>>(
            solid.volumes.n, mechanics.shell_patches->p, gas.channels.p, mechanics.shell_damage->p,
            gas.compartments_a.p, mechanical_pressure(), lookahead, mechanics.fracture_active->p);
        if (mechanics.fracture_pixels)
            pixel_activity_kernel<<<work_blocks(mechanics.fracture_pixels->n), step.work_threads>>>(
                pixel_view(), gas.compartments_a.p, mechanical_pressure(), lookahead,
                mechanics.fracture_active->p);
    }
    apply_step_floor(cap);
    mechanics.fracture_substeps = 1;
    if (mechanics.prefix_solid) {
        if (mechanics.fracture_active && gas.cuda_gas && step.selected.fracture_active == 0)
            return true;
        const double before = step.selected.duration;
        if (mechanics.fracture_active && gas.cuda_gas) {
            // Subcycle feedback only if an actual rupture event is due, not
            // for mere overpressure while the stochastic clocks are waiting.
            if (step.selected.fracture_active & 1)
                mechanics.fracture_substeps = std::max(1, int(std::ceil(before / .005)));
        }
        const double mechanics_dt = before / mechanics.fracture_substeps;
        if (mechanics.fracture_substeps > 1)
            set_step_controls<<<1, 1>>>(step.dt.p, nullptr, mechanics_dt);
        apply_leading_shell(time, runtime);
        // Both transfer geometries see the NEW aperture and the energy
        // already spent on fracture. If that needs a smaller dt, redo the
        // whole proposal, including destruction, from committed inputs.
        propose_gas_transport(time);
        select_solid_step(time, before, safety, runtime);
        select_gas_step(time, safety, runtime);
        apply_step_floor(before);
        const double after = step.selected.duration;
        if (after < before * (1 - 1e-12)) {
            ++step.profiling.split_step_retries;
            if (.95 * after < retry_floor)
                ++step.profiling.floor_bounded_retries;
            cap = retry_time_cap(cap, after, retry_floor);
            return false;
        }
    }
    return true;
}

void CudaSolver::Impl::prepare_thermal_candidate(double time, const RuntimeParameters& runtime) {
    propose_edges(runtime, time);
    propose_local_chemistry(time, runtime);
    gather_solid_candidate(time, runtime);
    if (gas.compartments_a.n)
        gas_heat_stage_kernel<<<work_blocks(gas.compartments_a.n), step.work_threads>>>(
            gas.compartments_a.n, gas.compartments_a.p, gas.stage->p, gas.patches_rows->view(), gas.flux.p,
            gas.sources_rows->view(), solid.source_transfer.p, scenario.gas_model, step.dt.p);
    const double solid_speed = runtime.modules.solid_runaway ? runtime.runaway_power_scale : 0.;
    equilibrate(solid.state_b.p, gas.stage->p, solid_speed);

    if (solid.has_volatile && runtime.modules.solid_runaway)
        volatile_phase_kernel<<<work_blocks(gas.compartments_a.n), step.work_threads>>>(
            gas.compartments_a.n, gas.mass_bindings->p, solid.volumes.p, solid.materials.p, solid.state_b.p,
            gas.stage->p, scenario.gas_model, step.dt.p);
    if (solid.has_residue_oxidation && runtime.modules.solid_runaway)
        residue_oxidation_kernel<<<work_blocks(gas.compartments_a.n), step.work_threads>>>(
            gas.compartments_a.n, gas.mass_bindings->p, solid.volumes.p, solid.materials.p, solid.state_b.p,
            gas.stage->p, scenario.gas_model, step.dt.p);
}

double CudaSolver::Impl::prepare_cuda_mass_candidate(double time, const RuntimeParameters& runtime) {
    const double solid_speed = runtime.modules.solid_runaway ? runtime.runaway_power_scale : 0.;
    if (gas.channels.n)
        gas_channel_kernel<<<work_blocks(gas.channels.n), step.work_threads>>>(
            gas.channels.n, gas.channels.p, gas.channel_state.p, gas.channel_next.p, gas.stage->p,
            solid.macro_cells.p, scenario.gas_model, device_time(time), gas.config.p,
            gas.channels_rows->view(), gas.channel_mass_cap.p, solid.state_b.p, solid.volumes.p,
            solid.materials.p, mechanical_pressure());
    const double duration = step.selected.duration;
    const auto started = std::chrono::steady_clock::now();
    const double interval = duration / mechanics.fracture_substeps;
    auto* input = gas.stage->p;
    auto* output = gas.compartments_b.p;
    for (int stage = 0; stage < mechanics.fracture_substeps; ++stage) {
        if (stage > 0) {
            set_step_controls<<<1, 1>>>(step.dt.p, nullptr, interval);
            apply_leading_shell(time + stage * interval, runtime, solid.state_b.p, input, gas.channel_next.p);
            gas_channel_kernel<<<work_blocks(gas.channels.n), step.work_threads>>>(
                gas.channels.n, gas.channels.p, gas.channel_next.p, gas.channel_next.p, input,
                solid.macro_cells.p, scenario.gas_model, device_time(time) + stage * interval, gas.config.p,
                gas.channels_rows->view(), gas.channel_mass_cap.p, solid.state_b.p, solid.volumes.p,
                solid.materials.p, mechanical_pressure());
        }
        gas.cuda_gas->prepare(input, output, solid.state_b.p, gas.channel_next.p, interval, stage > 0, true,
                              runtime.modules.gas_combustion);
        ++step.profiling.fracture_gas_passes;
        equilibrate(solid.state_b.p, output, solid_speed);
        std::swap(input, output);
    }
    if (input != gas.compartments_b.p)
        check(cudaMemcpyAsync(gas.compartments_b.p, input, gas.compartments_b.n * sizeof(GasState),
                              cudaMemcpyDeviceToDevice),
              "coupled gas result");
    if (mechanics.fracture_substeps > 1)
        set_step_controls<<<1, 1>>>(step.dt.p, nullptr, duration);
    if (mechanics.fracture_substeps > 1)
        interval_mass_flow_kernel<<<work_blocks(gas.channels.n), step.work_threads>>>(
            gas.channels.n, gas.channel_state.p, gas.channel_next.p, duration);
    step.profiling.cuda_gas_s +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    equilibrate(solid.state_b.p, gas.compartments_b.p, solid_speed);
    if (solid.film_aging_ids && solid.film_aging_ids->n)
        finalize_film_aging_kernel<<<work_blocks(solid.film_aging_ids->n), step.work_threads>>>(
            solid.film_aging_ids->n, solid.film_aging_ids->p, solid.volumes.p, solid.materials.p,
            solid.state_a.p, solid.state_b.p, runtime, device_time(time), step.dt.p);
    if (gas.compartments_a.n)
        mixture_aging_kernel<<<work_blocks(gas.compartments_a.n), step.work_threads>>>(
            gas.compartments_a.n, gas.mass_bindings->p, solid.volumes.p, solid.materials.p, solid.state_a.p,
            solid.state_b.p, runtime, device_time(time), step.dt.p);
    return close_and_validate_candidate(time, runtime);
}

double CudaSolver::Impl::prepare_cpu_mass_candidate(double time, const RuntimeParameters& runtime) {
    if (gas.channels.n)
        gas_channel_kernel<<<work_blocks(gas.channels.n), step.work_threads>>>(
            gas.channels.n, gas.channels.p, gas.channel_state.p, gas.channel_next.p, gas.stage->p,
            solid.macro_cells.p, scenario.gas_model, device_time(time), gas.config.p,
            gas.channels_rows->view(), gas.channel_mass_cap.p, solid.state_b.p, solid.volumes.p,
            solid.materials.p, mechanical_pressure());
    double duration;
    check(cudaMemcpy(&duration, step.dt.p, sizeof(double), cudaMemcpyDeviceToHost), "CPU gas interval");
    // Download is the synchronization boundary: no CUDA kernel reads
    // partial CPU results. CPU only modifies disposable candidates.
    auto stamp = std::chrono::steady_clock::now();
    gas.stage->download(gas.host_gas);
    solid.state_b.download(gas.host_solid);
    gas.channel_next.download(gas.host_channels);
    auto now = std::chrono::steady_clock::now();
    step.profiling.download_s += std::chrono::duration<double>(now - stamp).count();
    stamp = now;
    gas.cpu_gas->advance(gas.host_gas, gas.host_solid, gas.host_channels, duration, &step.profiling.gas,
                         runtime.modules.gas_combustion);
    now = std::chrono::steady_clock::now();
    step.profiling.cpu_gas_s += std::chrono::duration<double>(now - stamp).count();
    stamp = now;
    gas.compartments_b.upload(gas.host_gas);
    solid.state_b.upload(gas.host_solid);
    gas.channel_next.upload(gas.host_channels);
    step.profiling.upload_s +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - stamp).count();
    equilibrate(solid.state_b.p, gas.compartments_b.p,
                runtime.modules.solid_runaway ? runtime.runaway_power_scale : 0.);
    if (gas.compartments_a.n)
        mixture_aging_kernel<<<work_blocks(gas.compartments_a.n), step.work_threads>>>(
            gas.compartments_a.n, gas.mass_bindings->p, solid.volumes.p, solid.materials.p, solid.state_a.p,
            solid.state_b.p, runtime, device_time(time), step.dt.p);
    return close_and_validate_candidate(time, runtime);
}

bool CudaSolver::Impl::prepare_explicit_mass_candidate(double time, double& cap, double safety,
                                                       double retry_floor, const RuntimeParameters& runtime,
                                                       double& accepted_dt) {
    // B: independent pressure geometry. Heat just supplied in A can change
    // pressure substantially, so recheck its budget before moving mass.
    check(cudaMemcpyAsync(gas.mass_dt->p, step.dt.p, sizeof(double), cudaMemcpyDeviceToDevice),
          "mass dt proposal");
    check(cudaMemcpyAsync(gas.mass_dt->p + 1, step.dt.p, sizeof(double), cudaMemcpyDeviceToDevice),
          "thermal dt snapshot");
    if (gas.channels.n)
        gas_channel_kernel<<<work_blocks(gas.channels.n), step.work_threads>>>(
            gas.channels.n, gas.channels.p, gas.channel_state.p, gas.channel_next.p, gas.stage->p,
            solid.macro_cells.p, scenario.gas_model, device_time(time), gas.config.p,
            gas.channels_rows->view(), gas.channel_mass_cap.p, solid.state_b.p, solid.volumes.p,
            solid.materials.p, mechanical_pressure());

    if (gas.compartments_a.n)
        gas_limit_kernel<<<blocks(gas.compartments_a.n), 128>>>(
            gas.compartments_a.n, gas.stage->p, gas.channels_rows->view(), gas.channels.p,
            gas.channel_next.p, gas.patches_rows->view(), gas.conductance.p, gas.flux.p,
            gas.sources_rows->view(), solid.volumes.p, solid.materials.p, solid.state_b.p,
            scenario.gas_model, gas.mass_dt->p, runtime, safety, gas.config.p, gas.channel_mass_cap.p,
            nullptr, true);
    double proposed[2];
    check(cudaMemcpy(proposed, gas.mass_dt->p, sizeof(proposed), cudaMemcpyDeviceToHost),
          "split budget completion");
    if (!std::isfinite(proposed[0]) || proposed[0] <= 0)
        throw std::runtime_error("Invalid mass substep budget");
    if (proposed[0] < proposed[1] * (1 - 1e-12)) {
        ++step.profiling.split_step_retries;
        if (.95 * proposed[0] < retry_floor)
            ++step.profiling.floor_bounded_retries;
        cap = retry_time_cap(cap, proposed[0], retry_floor);
        return false; // all candidate inventories are discarded, including A
    }
    if (gas.channels.n)
        gas_transfer_kernel<<<work_blocks(gas.channels.n), step.work_threads>>>(
            gas.channels.n, gas.channels.p, gas.channel_next.p, gas.channel_state.p, gas.channel_next.p,
            gas.stage->p, scenario.gas_model, step.dt.p, gas.channel_mass_cap.p, gas.channel_transfer.p);
    if (gas.compartments_a.n) {
        gas_reaction_kernel<<<work_blocks(gas.compartments_a.n), step.work_threads>>>(
            gas.compartments_a.n, gas.stage->p, gas.config.p, gas.channels_rows->view(), gas.channels.p,
            gas.channel_transfer.p, gas.sources_rows->view(), solid.source_transfer.p, step.dt.p,
            gas.reaction.p, true, runtime.modules.gas_combustion);
        gas_advance_kernel<<<work_blocks(gas.compartments_a.n), step.work_threads>>>(
            gas.compartments_a.n, gas.stage->p, gas.compartments_b.p, gas.config.p,
            gas.channels_rows->view(), gas.channels.p, gas.channel_transfer.p, gas.patches_rows->view(),
            gas.flux.p, gas.sources_rows->view(), solid.source_transfer.p, gas.reaction.p,
            scenario.gas_model, step.dt.p, true);
    }
    equilibrate(solid.state_b.p, gas.compartments_b.p,
                runtime.modules.solid_runaway ? runtime.runaway_power_scale : 0.);
    if (gas.compartments_a.n)
        mixture_aging_kernel<<<work_blocks(gas.compartments_a.n), step.work_threads>>>(
            gas.compartments_a.n, gas.mass_bindings->p, solid.volumes.p, solid.materials.p, solid.state_a.p,
            solid.state_b.p, runtime, device_time(time), step.dt.p);
    // New thermal weakening belongs to the next leading fracture step.
    // Legacy modes may still perform trailing mechanical work in closure.
    // Validate all ledgers before anything can be committed.
    accepted_dt = close_and_validate_candidate(time, runtime);
    return true;
}
