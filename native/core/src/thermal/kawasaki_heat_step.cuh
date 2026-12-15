// Host orchestration only. Colors are built lazily once for the immutable mesh.
void CudaSolver::Impl::initialize_heat_colors() {
    if (solid.heat_nodes)
        return;
    solid.heat_observation_dt = std::make_unique<gpu::DeviceBuffer<double>>(1);
    solid.heat_observation_dt->upload({0.});
    std::vector<HeatEndpoint> nodes;
    std::vector<int> ids(mesh.volumes.size());
    for (std::size_t object = 0; object < scenario.cells.size(); ++object) {
        const int begin = mesh.object_offsets[object], end = mesh.object_offsets[object + 1];
        if (scenario.cells[object].isothermal) {
            double capacity = 0.;
            for (int i = begin; i < end; ++i) {
                ids[i] = int(nodes.size());
                capacity += mesh.volumes[i].capacity_j_per_k;
            }
            nodes.push_back({begin, end, capacity});
        } else {
            for (int i = begin; i < end; ++i) {
                ids[i] = int(nodes.size());
                nodes.push_back({i, i + 1, mesh.volumes[i].capacity_j_per_k});
            }
        }
    }
    std::vector<std::vector<int>> used(nodes.size()), colors;
    for (std::size_t e = 0; e < mesh.links.size(); ++e) {
        const auto& link = mesh.links[e];
        const int a = ids[link.a], b = link.b >= 0 ? ids[link.b] : -1;
        if (a == b)
            continue;
        int color = 0;
        const auto occupied = [&](int node, int c) {
            return node >= 0 && std::find(used[node].begin(), used[node].end(), c) != used[node].end();
        };
        while (occupied(a, color) || occupied(b, color))
            ++color;
        if (color == int(colors.size()))
            colors.emplace_back();
        colors[color].push_back(int(e));
        used[a].push_back(color);
        if (b >= 0)
            used[b].push_back(color);
    }
    std::vector<int> flat;
    solid.heat_color_offsets = {0};
    for (const auto& color : colors) {
        flat.insert(flat.end(), color.begin(), color.end());
        solid.heat_color_offsets.push_back(int(flat.size()));
    }
    solid.heat_nodes = std::make_unique<gpu::DeviceBuffer<HeatEndpoint>>(nodes.size());
    solid.heat_nodes->upload(nodes);
    solid.heat_node_ids = std::make_unique<gpu::DeviceBuffer<int>>(ids.size());
    solid.heat_node_ids->upload(ids);
    solid.heat_edge_ids = std::make_unique<gpu::DeviceBuffer<int>>(flat.size());
    solid.heat_edge_ids->upload(flat);
    solid.heat_device_offsets = std::make_unique<gpu::DeviceBuffer<int>>(solid.heat_color_offsets.size());
    solid.heat_device_offsets->upload(solid.heat_color_offsets);
    int dev = 0, supported = 0, resident = 0, sms = 0;
    check(cudaGetDevice(&dev), "heat device");
    check(cudaDeviceGetAttribute(&supported, cudaDevAttrCooperativeLaunch, dev), "heat cooperative support");
    if (supported && flat.size() > 1000) {
        check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev), "heat SM count");
        check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, heat_sweep_kernel, 128, 0),
              "heat sweep occupancy");
        solid.heat_sweep_blocks = std::min(sms, resident * sms);
    }
}

void CudaSolver::Impl::apply_local_heat(double time, const RuntimeParameters& runtime) {
    // Palindromic matching sweep: EVERY edge receives dt/2 twice. Dividing dt
    // by number of colors would artificially slow diffusion as degree grows.
    const int colors = int(solid.heat_color_offsets.size()) - 1;
    const double duration = step.selected.duration;
    // Keep the old spatial accuracy scale, but only repeat cheap solid pairs.
    // Sources, gas inventory and reaction clocks still advance exactly once.
    const int substeps =
        step.capturing_batch ? 1 : std::max(1, int(std::ceil(duration / solid.thermal_step_limit)));
    for (int substep = 0; substep < substeps; ++substep) {
        if (substep > 0) {
            // Refresh temperature-dependent S on the candidate, without advancing
            // interface damage/reaction clocks a second time.
            const double at = time + substep * duration / substeps;
            evaluate_edges<0>(runtime, at, solid.state_b.p, solid.edge_next.p, solid.heat_observation_dt->p);
            evaluate_edges<1>(runtime, at, solid.state_b.p, solid.edge_next.p, solid.heat_observation_dt->p);
            evaluate_edges<2>(runtime, at, solid.state_b.p, solid.edge_next.p, solid.heat_observation_dt->p);
            evaluate_edges<3>(runtime, at, solid.state_b.p, solid.edge_next.p, solid.heat_observation_dt->p);
        }
        HeatSweep sweep{
            colors,
            int(solid.heat_nodes->n),
            solid.heat_device_offsets->p,
            solid.heat_edge_ids->p,
            solid.links.p,
            solid.heat_nodes->p,
            solid.heat_node_ids->p,
            solid.volumes.p,
            solid.materials.p,
            solid.state_b.p,
            solid.edge_next.p,
            step.dt.p,
            device_time(time),
            solid.profile_offsets.p,
            solid.profile_points->p,
            solid.heat_seed,
            DeviceValue<std::uint64_t>(solid.heat_sequence,
                                       step.capturing_batch ? &step.batch->clock.p->heat_sequence : nullptr),
            runtime.runaway_power_scale,
            substeps,
            substep,
            solid.thermal_mc,
            step.capturing_batch ? solid.thermal_step_limit : 0.};
        if (solid.heat_sweep_blocks) {
            void* arguments[]{&sweep};
            check(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(heat_sweep_kernel),
                                              solid.heat_sweep_blocks, 128, arguments),
                  "local heat sweep");
            continue;
        }
        for (int pass = 0; pass < 2; ++pass)
            for (int k = 0; k < colors; ++k) {
                const int color = pass ? colors - 1 - k : k;
                const int begin = solid.heat_color_offsets[color],
                          count = solid.heat_color_offsets[color + 1] - begin;
                heat_color_kernel<<<work_blocks(count), step.work_threads>>>(sweep, begin, begin + count,
                                                                             pass);
            }
        heat_refresh_kernel<<<work_blocks(solid.heat_nodes->n), step.work_threads>>>(sweep);
    }
}
