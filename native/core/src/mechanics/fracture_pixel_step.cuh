void CudaSolver::Impl::initialize_fracture_pixels(std::vector<DeviceChannel>& channel_data) {
    mechanics.fracture_mesh = build_fracture_mesh(scenario, mesh);
    if (mechanics.fracture_mesh.pixels.empty())
        return;
    const auto count = mechanics.fracture_mesh.pixels.size();
    mechanics.fracture_pixels = std::make_unique<gpu::DeviceBuffer<FracturePixel>>(count);
    mechanics.fracture_pixels->upload(mechanics.fracture_mesh.pixels);
    mechanics.fracture_bindings =
        std::make_unique<gpu::DeviceBuffer<FractureBinding>>(mechanics.fracture_mesh.bindings.size());
    mechanics.fracture_bindings->upload(mechanics.fracture_mesh.bindings);
    mechanics.pixel_groups = std::make_unique<gpu::DeviceBuffer<int>>(mechanics.fracture_mesh.groups.size());
    mechanics.pixel_groups->upload(mechanics.fracture_mesh.groups);
    mechanics.pixel_order = std::make_unique<gpu::DeviceBuffer<int>>(count);
    // Second half is per-pixel event-rate scratch, no persistent state.
    mechanics.pixel_load = std::make_unique<gpu::DeviceBuffer<double>>(2 * count);
    mechanics.pixel_delta = std::make_unique<gpu::DeviceBuffer<double>>(count);
    mechanics.pixel_budget = std::make_unique<gpu::DeviceBuffer<double>>(gas.compartments_a.n);
    mechanics.pixel_candidate = std::make_unique<gpu::DeviceBuffer<ShellDamageState>>(count);
    std::vector<std::vector<int>> p(count), c(gas.channels.n), t(solid.volumes.n), g(gas.compartments_a.n);
    for (int i = 0; i < int(mechanics.fracture_mesh.bindings.size()); ++i) {
        const auto& b = mechanics.fracture_mesh.bindings[i];
        p[b.pixel].push_back(i);
        c[b.channel].push_back(i);
        t[b.thermal].push_back(i);
        g[channel_data[b.channel].from].push_back(i);
        channel_data[b.channel].fracture_pixels = true;
    }
    mechanics.pixels_by_pixel = std::make_unique<Incidence>(p);
    mechanics.pixels_by_channel = std::make_unique<Incidence>(c);
    mechanics.pixels_by_thermal = std::make_unique<Incidence>(t);
    mechanics.pixels_by_gas = std::make_unique<Incidence>(g);
}

PixelView CudaSolver::Impl::pixel_view() {
    return {int(mechanics.fracture_pixels->n),
            int(solid.volumes.n),
            mechanics.fracture_pixels->p,
            mechanics.fracture_bindings->p,
            mechanics.pixels_by_pixel->view(),
            mechanics.pixels_by_channel->view(),
            mechanics.pixels_by_thermal->view(),
            mechanics.pixels_by_gas->view(),
            gas.channels.p,
            mechanics.shell_damage->p,
            mechanics.pixel_candidate->p,
            mechanics.pixel_load->p,
            mechanics.pixel_delta->p,
            mechanics.pixel_order->p,
            mechanics.pixel_load->p + mechanics.fracture_pixels->n};
}

void CudaSolver::Impl::apply_fracture_pixels(double time, const RuntimeParameters& runtime,
                                             ThermalState* field, GasState* g, GasChannelState* states) {
    if (!mechanics.fracture_pixels)
        return;
    const auto view = pixel_view();
    const int count = int(mechanics.pixel_groups->n) - 1;
    pixel_sample_kernel<<<work_blocks(view.count), step.work_threads>>>(view, g, mechanical_pressure());
    pixel_propose_kernel<<<count, 128>>>(count, mechanics.pixel_groups->p, view, step.dt.p,
                                         runtime.damage_rate_scale);
    pixel_budget_kernel<<<work_blocks(gas.compartments_a.n), step.work_threads>>>(
        gas.compartments_a.n, view, g, scenario.gas_model, mechanics.pixel_budget->p);
    pixel_afford_kernel<<<work_blocks(count), step.work_threads>>>(
        count, mechanics.pixel_groups->p, view, mechanics.pixel_budget->p, step.dt.p,
        runtime.damage_rate_scale);
    pixel_accept_kernel<<<work_blocks(view.count), step.work_threads>>>(view);
    pixel_channel_kernel<<<work_blocks(gas.channels.n), step.work_threads>>>(gas.channels.n, view, states,
                                                                             device_time(time));
    pixel_spend_kernel<<<work_blocks(gas.compartments_a.n), step.work_threads>>>(
        gas.compartments_a.n, view, g, scenario.gas_model);
    pixel_solid_kernel<<<work_blocks(solid.volumes.n), step.work_threads>>>(
        solid.volumes.n, view, field, solid.volumes.p, solid.materials.p, runtime.runaway_power_scale);
}
