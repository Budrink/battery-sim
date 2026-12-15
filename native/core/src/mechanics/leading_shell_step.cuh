// Transaction boundary for the leading fracture operator. Keep rollback out
// of the constitutive kernels and restore inputs on return, retry or exception.
void CudaSolver::Impl::begin_prefix_inputs() {
    if (!mechanics.prefix_solid)
        return;
    check(cudaMemcpyAsync(mechanics.prefix_solid->p, solid.state_a.p,
                          solid.state_a.n * sizeof(ThermalState), cudaMemcpyDeviceToDevice),
          "prefix solid copy");
    check(cudaMemcpyAsync(mechanics.prefix_gas->p, gas.compartments_a.p,
                          gas.compartments_a.n * sizeof(GasState), cudaMemcpyDeviceToDevice),
          "prefix gas copy");
    check(cudaMemcpyAsync(mechanics.prefix_channels->p, gas.channel_state.p,
                          gas.channel_state.n * sizeof(GasChannelState), cudaMemcpyDeviceToDevice),
          "prefix channels copy");
    check(cudaMemcpyAsync(mechanics.prefix_shell->p, mechanics.shell_damage->p,
                          mechanics.shell_damage->n * sizeof(ShellDamageState), cudaMemcpyDeviceToDevice),
          "prefix shell copy");
    mechanics.prefix_solid->swap_device_pointer(solid.state_a);
    mechanics.prefix_gas->swap_device_pointer(gas.compartments_a);
    mechanics.prefix_channels->swap_device_pointer(gas.channel_state);
    mechanics.prefix_shell->swap_device_pointer(*mechanics.shell_damage);
    mechanics.prefix_inputs_active = true;
    mechanics.prefix_applied = false;
}

void CudaSolver::Impl::restore_prefix_inputs() noexcept {
    if (!mechanics.prefix_inputs_active)
        return;
    mechanics.prefix_solid->swap_device_pointer(solid.state_a);
    mechanics.prefix_gas->swap_device_pointer(gas.compartments_a);
    mechanics.prefix_channels->swap_device_pointer(gas.channel_state);
    mechanics.prefix_shell->swap_device_pointer(*mechanics.shell_damage);
    mechanics.prefix_inputs_active = false;
    mechanics.prefix_applied = false;
}

void CudaSolver::Impl::apply_leading_shell(double time, const RuntimeParameters& runtime, ThermalState* field,
                                           GasState* g, GasChannelState* states) {
    if (!field)
        field = solid.state_a.p;
    if (!g)
        g = gas.compartments_a.p;
    if (!states)
        states = gas.channel_state.p;
    auto* snapshot =
        mechanics.fracture_pressure_snapshot ? mechanics.fracture_pressure_snapshot->p : gas.stage->p;
    check(cudaMemcpyAsync(snapshot, g, gas.compartments_a.n * sizeof(GasState), cudaMemcpyDeviceToDevice),
          "leading pressure snapshot");
    if (mechanics.plate_delta) {
        const int count = int(mechanics.fracture_group_offsets->n) - 1;
        plate_front_proposal_kernel<<<work_blocks(count), step.work_threads>>>(
            count, mechanics.fracture_group_offsets->p, mechanics.shell_patches->p, gas.channels.p,
            mechanics.shell_damage->p, snapshot, mechanics.plate_delta->p, mechanics.plate_order->p,
            step.dt.p, runtime.damage_rate_scale, mechanical_pressure(), mechanics.plate_clocks->p);
        plate_fracture_budget_kernel<<<work_blocks(gas.compartments_a.n), step.work_threads>>>(
            gas.compartments_a.n, gas.channels_rows->view(), gas.channels.p, solid.object_offsets.p,
            mechanics.shell_patches->p, mechanics.shell_damage->p, snapshot, scenario.gas_model,
            mechanics.plate_delta->p, mechanics.fracture_budget_scale->p, step.dt.p,
            runtime.damage_rate_scale, mechanical_pressure());
        plate_front_afford_kernel<<<work_blocks(count), step.work_threads>>>(
            count, mechanics.fracture_group_offsets->p, mechanics.shell_patches->p, gas.channels.p,
            mechanics.plate_delta->p, mechanics.plate_order->p, mechanics.fracture_budget_scale->p,
            mechanics.shell_damage->p, mechanics.plate_clocks->p, snapshot, step.dt.p,
            runtime.damage_rate_scale, mechanical_pressure());
    }
    leading_shell_apply_kernel<<<work_blocks(gas.compartments_a.n), step.work_threads>>>(
        gas.compartments_a.n, gas.channels_rows->view(), gas.channels.p, solid.object_offsets.p,
        mechanics.shell_patches->p, mechanics.shell_damage->p, solid.volumes.p, solid.materials.p, field,
        snapshot, g, scenario.gas_model, states, step.dt.p, runtime.damage_rate_scale,
        runtime.runaway_power_scale, mechanics.plate_delta ? mechanics.plate_delta->p : nullptr,
        mechanics.fracture_budget_scale ? mechanics.fracture_budget_scale->p : nullptr, mechanical_pressure(),
        mechanics.plate_clocks ? mechanics.plate_clocks->p : nullptr);
    apply_fracture_pixels(time, runtime, field, g, states);
    shell_aperture_kernel<<<work_blocks(gas.channels.n), step.work_threads>>>(
        gas.channels.n, gas.channels.p, solid.object_offsets.p, mechanics.shell_patches->p,
        mechanics.shell_damage->p, states, device_time(time), step.dt.p, true);
    equilibrate(field, g, runtime.runaway_power_scale);
    mechanics.prefix_applied = true;
}
