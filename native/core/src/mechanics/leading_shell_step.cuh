// Transaction boundary for the leading fracture operator. Keep rollback out
// of the constitutive kernels and restore inputs on return, retry or exception.
void CudaSolver::Impl::begin_prefix_inputs() {
    if (!prefix_solid)
        return;
    check(cudaMemcpyAsync(prefix_solid->p, state_a.p, state_a.n * sizeof(ThermalState),
                          cudaMemcpyDeviceToDevice),
          "prefix solid copy");
    check(cudaMemcpyAsync(prefix_gas->p, gas_a.p, gas_a.n * sizeof(GasState), cudaMemcpyDeviceToDevice),
          "prefix gas copy");
    check(cudaMemcpyAsync(prefix_channels->p, channel_state.p, channel_state.n * sizeof(GasChannelState),
                          cudaMemcpyDeviceToDevice),
          "prefix channels copy");
    check(cudaMemcpyAsync(prefix_shell->p, shell_damage->p, shell_damage->n * sizeof(ShellDamageState),
                          cudaMemcpyDeviceToDevice),
          "prefix shell copy");
    std::swap(prefix_solid->p, state_a.p);
    std::swap(prefix_gas->p, gas_a.p);
    std::swap(prefix_channels->p, channel_state.p);
    std::swap(prefix_shell->p, shell_damage->p);
    prefix_inputs_active = true;
    prefix_applied = false;
}
void CudaSolver::Impl::restore_prefix_inputs() noexcept {
    if (!prefix_inputs_active)
        return;
    std::swap(prefix_solid->p, state_a.p);
    std::swap(prefix_gas->p, gas_a.p);
    std::swap(prefix_channels->p, channel_state.p);
    std::swap(prefix_shell->p, shell_damage->p);
    prefix_inputs_active = false;
    prefix_applied = false;
}
void CudaSolver::Impl::apply_leading_shell(double time, const RuntimeParameters& runtime,
                                          ThermalState* solid, GasState* gas, GasChannelState* states) {
    if (!solid) solid = state_a.p;
    if (!gas) gas = gas_a.p;
    if (!states) states = channel_state.p;
    auto* snapshot = fracture_pressure_snapshot ? fracture_pressure_snapshot->p : gas_stage->p;
    check(cudaMemcpyAsync(snapshot, gas, gas_a.n * sizeof(GasState), cudaMemcpyDeviceToDevice),
          "leading pressure snapshot");
    if (plate_delta) {
        const int count=fracture_group_offsets->n-1;
        plate_front_proposal_kernel<<<work_blocks(count), work_threads>>>(
            count, fracture_group_offsets->p, shell_patches->p, channels.p, shell_damage->p, snapshot,
            plate_delta->p, plate_order->p, dt.p, runtime.damage_rate_scale, mechanical_pressure(), plate_clocks->p);
        plate_fracture_budget_kernel<<<work_blocks(gas_a.n), work_threads>>>(
            gas_a.n, gas_channels_rows->view(), channels.p, object_offsets.p, shell_patches->p,
            shell_damage->p, snapshot, scenario.gas_model, plate_delta->p, fracture_budget_scale->p, dt.p,
            runtime.damage_rate_scale, mechanical_pressure());
        plate_front_afford_kernel<<<work_blocks(count), work_threads>>>(
            count, fracture_group_offsets->p, shell_patches->p, channels.p, plate_delta->p, plate_order->p,
            fracture_budget_scale->p, shell_damage->p, plate_clocks->p, snapshot, dt.p,
            runtime.damage_rate_scale, mechanical_pressure());
    }
    leading_shell_apply_kernel<<<work_blocks(gas_a.n), work_threads>>>(
        gas_a.n, gas_channels_rows->view(), channels.p, object_offsets.p, shell_patches->p, shell_damage->p,
        volumes.p, materials.p, solid, snapshot, gas, scenario.gas_model, states, dt.p,
        runtime.damage_rate_scale, runtime.runaway_power_scale, plate_delta ? plate_delta->p : nullptr,
        fracture_budget_scale ? fracture_budget_scale->p : nullptr, mechanical_pressure(),
        plate_clocks ? plate_clocks->p : nullptr);
    apply_fracture_pixels(time, runtime, solid, gas, states);
    shell_aperture_kernel<<<work_blocks(channels.n), work_threads>>>(channels.n, channels.p, object_offsets.p,
                                                                     shell_patches->p, shell_damage->p,
                                                                     states, device_time(time), dt.p, true);
    equilibrate(solid, gas, runtime.runaway_power_scale);
    prefix_applied = true;
}
