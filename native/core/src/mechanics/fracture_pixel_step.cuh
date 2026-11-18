void CudaSolver::Impl::initialize_fracture_pixels(std::vector<DeviceChannel>& channel_data) {
    fracture_mesh = build_fracture_mesh(scenario,mesh);
    if(fracture_mesh.pixels.empty())return;
    const auto count=fracture_mesh.pixels.size();
    fracture_pixels=std::make_unique<Buffer<FracturePixel>>(count);
    fracture_pixels->upload(fracture_mesh.pixels);
    fracture_bindings=std::make_unique<Buffer<FractureBinding>>(fracture_mesh.bindings.size());
    fracture_bindings->upload(fracture_mesh.bindings);
    pixel_groups=std::make_unique<Buffer<int>>(fracture_mesh.groups.size());
    pixel_groups->upload(fracture_mesh.groups);
    pixel_order=std::make_unique<Buffer<int>>(count);
    // Second half is per-pixel event-rate scratch, no persistent state.
    pixel_load=std::make_unique<Buffer<double>>(2*count);
    pixel_delta=std::make_unique<Buffer<double>>(count);
    pixel_budget=std::make_unique<Buffer<double>>(gas_a.n);
    pixel_candidate=std::make_unique<Buffer<ShellDamageState>>(count);
    std::vector<std::vector<int>> p(count),c(channels.n),t(volumes.n),g(gas_a.n);
    for(int i=0;i<int(fracture_mesh.bindings.size());++i){
        const auto& b=fracture_mesh.bindings[i];
        p[b.pixel].push_back(i);c[b.channel].push_back(i);t[b.thermal].push_back(i);
        g[channel_data[b.channel].from].push_back(i);
        channel_data[b.channel].fracture_pixels=true;
    }
    pixels_by_pixel=std::make_unique<Incidence>(p);pixels_by_channel=std::make_unique<Incidence>(c);
    pixels_by_thermal=std::make_unique<Incidence>(t);pixels_by_gas=std::make_unique<Incidence>(g);
}
PixelView CudaSolver::Impl::pixel_view() {
    return {int(fracture_pixels->n),int(volumes.n),fracture_pixels->p,fracture_bindings->p,
        pixels_by_pixel->view(),pixels_by_channel->view(),pixels_by_thermal->view(),pixels_by_gas->view(),
        channels.p,shell_damage->p,pixel_candidate->p,pixel_load->p,pixel_delta->p,pixel_order->p,
        pixel_load->p+fracture_pixels->n};
}
void CudaSolver::Impl::apply_fracture_pixels(double time,const RuntimeParameters& runtime,
                                            ThermalState* solid,GasState* gas,GasChannelState* states) {
    if(!fracture_pixels)return;
    const auto view=pixel_view();const int count=pixel_groups->n-1;
    pixel_sample_kernel<<<work_blocks(view.count),work_threads>>>(view,gas,mechanical_pressure());
    pixel_propose_kernel<<<count,128>>>(count,pixel_groups->p,view,dt.p,runtime.damage_rate_scale);
    pixel_budget_kernel<<<work_blocks(gas_a.n),work_threads>>>(gas_a.n,view,gas,scenario.gas_model,pixel_budget->p);
    pixel_afford_kernel<<<work_blocks(count),work_threads>>>(count,pixel_groups->p,view,pixel_budget->p,dt.p,runtime.damage_rate_scale);
    pixel_accept_kernel<<<work_blocks(view.count),work_threads>>>(view);
    pixel_channel_kernel<<<work_blocks(channels.n),work_threads>>>(channels.n,view,states,device_time(time));
    pixel_spend_kernel<<<work_blocks(gas_a.n),work_threads>>>(gas_a.n,view,gas,scenario.gas_model);
    pixel_solid_kernel<<<work_blocks(volumes.n),work_threads>>>(volumes.n,view,solid,volumes.p,materials.p,runtime.runaway_power_scale);
}
