// Internal stage implementations. Read mass_step.cuh first for execution order.
// Each stage writes candidate buffers only; the caller owns retry/commit.
bool CudaSolver::Impl::prepare_fracture_candidate(double time, double& cap, double safety, double retry_floor,
                                                  const RuntimeParameters& runtime) {
    propose_gas_transport(time);
    select_solid_step(time, cap, safety, runtime);
    select_gas_step(time, safety, runtime);
    if (fracture_active && cuda_gas) {
        const FractureLookahead lookahead{dt.p, hard_dt.p, cap,
                                         scenario.settings.minimum_dt_s, runtime.damage_rate_scale};
        check(cudaMemsetAsync(fracture_active->p, 0, sizeof(int)), "fracture activity reset");
        stochastic_fracture_activity_kernel<<<work_blocks(volumes.n), work_threads>>>(
            volumes.n, shell_patches->p, channels.p, shell_damage->p, gas_a.p,
            mechanical_pressure(), lookahead, fracture_active->p);
        if (fracture_pixels)
            pixel_activity_kernel<<<work_blocks(fracture_pixels->n),work_threads>>>(
                pixel_view(),gas_a.p,mechanical_pressure(),lookahead,fracture_active->p);
    }
    apply_step_floor(cap);
    fracture_substeps = 1;
    if (prefix_solid) {
        if (fracture_active && cuda_gas && selected_step.fracture_active == 0)
            return true;
        const double before = selected_step.duration;
        if (fracture_active && cuda_gas) {
            // Subcycle feedback only if an actual rupture event is due, not
            // for mere overpressure while the stochastic clocks are waiting.
            if (selected_step.fracture_active & 1) fracture_substeps = std::max(1, int(std::ceil(before / .005)));
        }
        const double mechanics_dt = before / fracture_substeps;
        if (fracture_substeps > 1) set_step_controls<<<1, 1>>>(dt.p, nullptr, mechanics_dt);
        apply_leading_shell(time, runtime);
        // Both transfer geometries see the NEW aperture and the energy
        // already spent on fracture. If that needs a smaller dt, redo the
        // whole proposal, including destruction, from committed inputs.
        propose_gas_transport(time);
        select_solid_step(time, before, safety, runtime);
        select_gas_step(time, safety, runtime);
        apply_step_floor(before);
        const double after = selected_step.duration;
        if (after < before * (1 - 1e-12)) {
            ++profiling.split_step_retries;
            if (.95 * after < retry_floor)
                ++profiling.floor_bounded_retries;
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
    if (gas_a.n)
        gas_heat_stage_kernel<<<work_blocks(gas_a.n), work_threads>>>(
            gas_a.n, gas_a.p, gas_stage->p, gas_patches_rows->view(), gas_flux.p, gas_sources_rows->view(),
            source_transfer.p, scenario.gas_model, dt.p);
    const double solid_speed = runtime.modules.solid_runaway ? runtime.runaway_power_scale : 0.;
    equilibrate(state_b.p, gas_stage->p, solid_speed);

    if (has_volatile && runtime.modules.solid_runaway)
        volatile_phase_kernel<<<work_blocks(gas_a.n), work_threads>>>(gas_a.n, mass_bindings->p, volumes.p,
                                                                      materials.p, state_b.p, gas_stage->p,
                                                                      scenario.gas_model, dt.p);
}
double CudaSolver::Impl::prepare_cuda_mass_candidate(double time, const RuntimeParameters& runtime) {
    const double solid_speed = runtime.modules.solid_runaway ? runtime.runaway_power_scale : 0.;
    if (channels.n)
        gas_channel_kernel<<<work_blocks(channels.n), work_threads>>>(
            channels.n, channels.p, channel_state.p, channel_next.p, gas_stage->p, macro_cells.p,
            scenario.gas_model, device_time(time), gas_config.p, gas_channels_rows->view(), channel_mass_cap.p, state_b.p,
            volumes.p, materials.p, mechanical_pressure());
    const double duration = selected_step.duration;
    const auto started = std::chrono::steady_clock::now();
    const double interval = duration / fracture_substeps;
    auto* input = gas_stage->p;
    auto* output = gas_b.p;
    for (int stage = 0; stage < fracture_substeps; ++stage) {
        if (stage > 0) {
            set_step_controls<<<1, 1>>>(dt.p, nullptr, interval);
            apply_leading_shell(time + stage * interval, runtime, state_b.p, input, channel_next.p);
            gas_channel_kernel<<<work_blocks(channels.n), work_threads>>>(
                channels.n, channels.p, channel_next.p, channel_next.p, input, macro_cells.p,
                scenario.gas_model, device_time(time) + stage * interval, gas_config.p, gas_channels_rows->view(),
                channel_mass_cap.p, state_b.p, volumes.p, materials.p, mechanical_pressure());
        }
        cuda_gas->prepare(input, output, state_b.p, channel_next.p, interval, stage > 0, true,
                          runtime.modules.gas_combustion);
        ++profiling.fracture_gas_passes;
        equilibrate(state_b.p, output, solid_speed);
        std::swap(input, output);
    }
    if (input != gas_b.p)
        check(cudaMemcpyAsync(gas_b.p, input, gas_b.n * sizeof(GasState), cudaMemcpyDeviceToDevice), "coupled gas result");
    if (fracture_substeps > 1) set_step_controls<<<1, 1>>>(dt.p, nullptr, duration);
    if (fracture_substeps > 1)
        interval_mass_flow_kernel<<<work_blocks(channels.n), work_threads>>>(
            channels.n, channel_state.p, channel_next.p, duration);
    profiling.cuda_gas_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    equilibrate(state_b.p, gas_b.p, solid_speed);
    if (film_aging_ids && film_aging_ids->n)
        finalize_film_aging_kernel<<<work_blocks(film_aging_ids->n), work_threads>>>(
            film_aging_ids->n, film_aging_ids->p, volumes.p, materials.p, state_a.p, state_b.p, runtime, device_time(time),
            dt.p);
    if (gas_a.n)
        mixture_aging_kernel<<<work_blocks(gas_a.n), work_threads>>>(
            gas_a.n, mass_bindings->p, volumes.p, materials.p, state_a.p, state_b.p, runtime, device_time(time), dt.p);
    return close_and_validate_candidate(time, runtime);
}
double CudaSolver::Impl::prepare_cpu_mass_candidate(double time, const RuntimeParameters& runtime) {
    if (channels.n)
        gas_channel_kernel<<<work_blocks(channels.n), work_threads>>>(
            channels.n, channels.p, channel_state.p, channel_next.p, gas_stage->p, macro_cells.p,
            scenario.gas_model, device_time(time), gas_config.p, gas_channels_rows->view(), channel_mass_cap.p, state_b.p,
            volumes.p, materials.p, mechanical_pressure());
    double duration;
    check(cudaMemcpy(&duration, dt.p, sizeof(double), cudaMemcpyDeviceToHost), "CPU gas interval");
    // Download is the synchronization boundary: no CUDA kernel reads
    // partial CPU results. CPU only modifies disposable candidates.
    auto stamp = std::chrono::steady_clock::now();
    gas_stage->download(host_gas);
    state_b.download(host_solid);
    channel_next.download(host_channels);
    auto now = std::chrono::steady_clock::now();
    profiling.download_s += std::chrono::duration<double>(now - stamp).count();
    stamp = now;
    cpu_gas->advance(host_gas, host_solid, host_channels, duration, &profiling.gas,
                     runtime.modules.gas_combustion);
    now = std::chrono::steady_clock::now();
    profiling.cpu_gas_s += std::chrono::duration<double>(now - stamp).count();
    stamp = now;
    gas_b.upload(host_gas);
    state_b.upload(host_solid);
    channel_next.upload(host_channels);
    profiling.upload_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - stamp).count();
    equilibrate(state_b.p, gas_b.p, runtime.modules.solid_runaway ? runtime.runaway_power_scale : 0.);
    if (gas_a.n)
        mixture_aging_kernel<<<work_blocks(gas_a.n), work_threads>>>(
            gas_a.n, mass_bindings->p, volumes.p, materials.p, state_a.p, state_b.p, runtime, device_time(time), dt.p);
    return close_and_validate_candidate(time, runtime);
}
bool CudaSolver::Impl::prepare_explicit_mass_candidate(double time, double& cap, double safety,
                                                       double retry_floor, const RuntimeParameters& runtime,
                                                       double& accepted_dt) {
    // B: independent pressure geometry. Heat just supplied in A can change
    // pressure substantially, so recheck its budget before moving mass.
    check(cudaMemcpyAsync(mass_dt->p, dt.p, sizeof(double), cudaMemcpyDeviceToDevice), "mass dt proposal");
    check(cudaMemcpyAsync(mass_dt->p + 1, dt.p, sizeof(double), cudaMemcpyDeviceToDevice),
          "thermal dt snapshot");
    if (channels.n)
        gas_channel_kernel<<<work_blocks(channels.n), work_threads>>>(
            channels.n, channels.p, channel_state.p, channel_next.p, gas_stage->p, macro_cells.p,
            scenario.gas_model, device_time(time), gas_config.p, gas_channels_rows->view(), channel_mass_cap.p, state_b.p,
            volumes.p, materials.p, mechanical_pressure());
    if (shell_patches)
        shell_feedback_limit_kernel<<<blocks(channels.n), 128>>>(
            channels.n, channels.p, object_offsets.p, shell_patches->p, shell_damage->p, shell_rates->p,
            gas_stage->p, gas_config.p, gas_channels_rows->view(), scenario.gas_model, state_b.p, volumes.p,
            materials.p, mass_dt->p);
    if (gas_a.n)
        gas_limit_kernel<<<blocks(gas_a.n), 128>>>(
            gas_a.n, gas_stage->p, gas_channels_rows->view(), channels.p, channel_next.p,
            gas_patches_rows->view(), gas_conductance.p, gas_flux.p, gas_sources_rows->view(), volumes.p,
            materials.p, state_b.p, scenario.gas_model, mass_dt->p, runtime, safety,
            gas_config.p, channel_mass_cap.p, shell_work_power ? shell_work_power->p : nullptr, true);
    double proposed[2];
    check(cudaMemcpy(proposed, mass_dt->p, sizeof(proposed), cudaMemcpyDeviceToHost),
          "split budget completion");
    if (!std::isfinite(proposed[0]) || proposed[0] <= 0)
        throw std::runtime_error("Invalid mass substep budget");
    if (proposed[0] < proposed[1] * (1 - 1e-12)) {
        ++profiling.split_step_retries;
        if (.95 * proposed[0] < retry_floor)
            ++profiling.floor_bounded_retries;
        cap = retry_time_cap(cap, proposed[0], retry_floor);
        return false; // all candidate inventories are discarded, including A
    }
    if (channels.n)
        gas_transfer_kernel<<<work_blocks(channels.n), work_threads>>>(
            channels.n, channels.p, channel_next.p, channel_state.p, channel_next.p, gas_stage->p,
            scenario.gas_model, dt.p, channel_mass_cap.p, channel_transfer.p);
    if (gas_a.n) {
        gas_reaction_kernel<<<work_blocks(gas_a.n), work_threads>>>(
            gas_a.n, gas_stage->p, gas_config.p, gas_channels_rows->view(), channels.p, channel_transfer.p,
            gas_sources_rows->view(), source_transfer.p, dt.p, gas_reaction.p, true,
            runtime.modules.gas_combustion);
        gas_advance_kernel<<<work_blocks(gas_a.n), work_threads>>>(
            gas_a.n, gas_stage->p, gas_b.p, gas_config.p, gas_channels_rows->view(), channels.p,
            channel_transfer.p, gas_patches_rows->view(), gas_flux.p, gas_sources_rows->view(),
            source_transfer.p, gas_reaction.p, scenario.gas_model, dt.p, true);
    }
    equilibrate(state_b.p, gas_b.p, runtime.modules.solid_runaway ? runtime.runaway_power_scale : 0.);
    if (gas_a.n)
        mixture_aging_kernel<<<work_blocks(gas_a.n), work_threads>>>(
            gas_a.n, mass_bindings->p, volumes.p, materials.p, state_a.p, state_b.p, runtime, device_time(time), dt.p);
    // New thermal weakening belongs to the next leading fracture step.
    // Legacy modes may still perform trailing mechanical work in closure.
    // Validate all ledgers before anything can be committed.
    accepted_dt = close_and_validate_candidate(time, runtime);
    return true;
}
