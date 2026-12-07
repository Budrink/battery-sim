// Host orchestration only. Colors are built lazily once for the immutable mesh.
void CudaSolver::Impl::initialize_heat_colors() {
    if (heat_nodes)
        return;
    heat_observation_dt = std::make_unique<Buffer<double>>(1);
    heat_observation_dt->upload({0.});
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
    heat_color_offsets = {0};
    for (const auto& color : colors) {
        flat.insert(flat.end(), color.begin(), color.end());
        heat_color_offsets.push_back(int(flat.size()));
    }
    heat_nodes = std::make_unique<Buffer<HeatEndpoint>>(nodes.size());
    heat_nodes->upload(nodes);
    heat_node_ids = std::make_unique<Buffer<int>>(ids.size());
    heat_node_ids->upload(ids);
    heat_edge_ids = std::make_unique<Buffer<int>>(flat.size());
    heat_edge_ids->upload(flat);
    heat_device_offsets = std::make_unique<Buffer<int>>(heat_color_offsets.size());
    heat_device_offsets->upload(heat_color_offsets);
    int device = 0, supported = 0, resident = 0, sms = 0;
    check(cudaGetDevice(&device), "heat device");
    check(cudaDeviceGetAttribute(&supported, cudaDevAttrCooperativeLaunch, device),
          "heat cooperative support");
    if (supported && flat.size() > 1000) {
        check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device), "heat SM count");
        check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, heat_sweep_kernel, 128, 0),
              "heat sweep occupancy");
        heat_sweep_blocks = std::min(sms, resident * sms);
    }
}
void CudaSolver::Impl::apply_local_heat(double time, const RuntimeParameters& runtime) {
    // Palindromic matching sweep: EVERY edge receives dt/2 twice. Dividing dt
    // by number of colors would artificially slow diffusion as degree grows.
    const int colors = int(heat_color_offsets.size()) - 1;
    const double duration = selected_step.duration;
    // Keep the old spatial accuracy scale, but only repeat cheap solid pairs.
    // Sources, gas inventory and reaction clocks still advance exactly once.
    const int substeps = capturing_batch ? 1 : std::max(1, int(std::ceil(duration / thermal_step_limit)));
    for (int substep = 0; substep < substeps; ++substep) {
        if (substep > 0) {
            // Refresh temperature-dependent S on the candidate, without advancing
            // interface damage/reaction clocks a second time.
            const double at = time + substep * duration / substeps;
            evaluate_edges<0>(runtime, at, state_b.p, edge_next.p, heat_observation_dt->p);
            evaluate_edges<1>(runtime, at, state_b.p, edge_next.p, heat_observation_dt->p);
            evaluate_edges<2>(runtime, at, state_b.p, edge_next.p, heat_observation_dt->p);
            evaluate_edges<3>(runtime, at, state_b.p, edge_next.p, heat_observation_dt->p);
        }
        HeatSweep sweep{colors, int(heat_nodes->n),
                        heat_device_offsets->p,
                        heat_edge_ids->p,
                        links.p,
                        heat_nodes->p,
                        heat_node_ids->p,
                        volumes.p,
                        materials.p,
                        state_b.p,
                        edge_next.p,
                        dt.p,
                        device_time(time),
                        profile_offsets.p,
                        profile_points->p,
                        heat_seed,
                        DeviceValue<std::uint64_t>(heat_sequence, capturing_batch ? &batch->clock.p->heat_sequence : nullptr),
                        runtime.runaway_power_scale,
                        substeps,
                        substep,
                        thermal_mc,
                        capturing_batch ? thermal_step_limit : 0.};
        if (heat_sweep_blocks) {
            void* arguments[]{&sweep};
            check(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(heat_sweep_kernel), heat_sweep_blocks,
                                              128, arguments),
                  "local heat sweep");
            continue;
        }
        for (int pass = 0; pass < 2; ++pass)
            for (int k = 0; k < colors; ++k) {
                const int color = pass ? colors - 1 - k : k;
                const int begin = heat_color_offsets[color], count = heat_color_offsets[color + 1] - begin;
                heat_color_kernel<<<work_blocks(count), work_threads>>>(sweep, begin, begin + count, pass);
            }
        heat_refresh_kernel<<<work_blocks(heat_nodes->n), work_threads>>>(sweep);
    }
}
