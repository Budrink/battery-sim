// GPU bench state composition, static topology upload and internal stage declarations.
// Private implementation fragment, included only by cuda_solver.cu.
//
// State is explicitly partitioned into five zero-overhead domains:
//   - solid      (SolidDomain)      thermal mesh, materials, committed/candidate state, MC heat
//   - electrical (ElectricalDomain) CG potential solver, pack circuits, drive profiles
//   - gas        (GasDomain)        compartments, channels, split-transport & CUDA/CPU adapters
//   - mechanics  (MechanicsDomain)  shell patches, fracture pixels, leading-fracture rollback
//   - step       (StepControl)      adaptive dt, validation status, CUDA Graph batch, profiling

struct CudaSolver::Impl {
    const Scenario& scenario;
    const ThermalMesh& mesh;
    std::string device;

    SolidDomain solid;
    ElectricalDomain electrical;
    GasDomain gas;
    MechanicsDomain mechanics;
    StepControl step;

    const double* mechanical_pressure() const noexcept {
        return mechanics.mechanical_pressure(scenario.gas_model);
    }
    DeviceScalar device_time(double time) const noexcept {
        return step.device_time(time);
    }
    DeviceScalar device_cap(double cap) const noexcept {
        return step.device_cap(cap);
    }
    int work_blocks(std::size_t n) const noexcept {
        return step.work_blocks(n);
    }

    Impl(const Scenario& s, const ThermalMesh& m, int tile)
        : scenario(s),
          mesh(m),
          solid(s, m),
          electrical(s, m),
          gas(s, m),
          step(tile) {
        validate_solver_configuration(tile);
        query_cuda_device();
        init_electrical_domain();
        init_solid_topology_and_materials();
        init_gas_domain();
        init_shell_mechanics();
        init_incidence_and_links();
    }

  private:
    void validate_solver_configuration(int tile) const {
        if (tile != 64 && tile != 128 && tile != 256)
            throw std::invalid_argument("Unsupported CUDA work tile size");
        const double floor = scenario.settings.minimum_dt_s;
        if (!std::isfinite(floor) || floor < 0. ||
            (floor > 0. && (floor < .005 || floor > scenario.settings.max_dt_s)))
            throw std::invalid_argument("Invalid minimum_dt_s: coarse integration requires >=0.005 s");
        if (floor > 0. && !scenario.gas_compartments.empty() &&
            !(scenario.gas_model.split_transport && scenario.gas_model.cuda_network_transport &&
              scenario.gas_model.coupled_gas_films))
            throw std::invalid_argument("Coarse gas integration requires CUDA network + coupled films");
        if (scenario.gas_model.directional_inertia &&
            !(scenario.gas_model.split_transport && scenario.gas_model.cuda_kawasaki_transport &&
              scenario.gas_model.cuda_network_transport && scenario.gas_model.averaged_network_transport))
            throw std::invalid_argument("Directional memory requires the split averaged CUDA adapter");
    }

    void query_cuda_device() {
        cudaDeviceProp info{};
        int id = 0;
        check(cudaGetDevice(&id), "CUDA device");
        check(cudaGetDeviceProperties(&info, id), "CUDA device properties");
        device = info.name;
    }

    void init_electrical_domain() {
        for (const auto& c : scenario.cells) {
            electrical.has_compliant_drive |= c.electrical.enabled && c.electrical.voltage_limited_current;
            electrical.has_rc_drive |= c.electrical.enabled && has_rc_relaxation_law(c.electrical);
        }
        electrical.objects.upload(electrical.mesh.objects);
        electrical.edge_offsets.upload(electrical.mesh.edge_offsets);
        electrical.offsets.upload(electrical.mesh.offsets);
        electrical.adjacency.upload(electrical.mesh.adjacency);
        electrical.edges.upload(electrical.mesh.edges);

        std::vector<CurrentPoint> drive, volts;
        for (const auto& c : scenario.cells)
            for (const auto& q : c.current_profile_a)
                drive.push_back({q[0], q[1]});
        for (const auto& c : scenario.cells)
            for (const auto& q : c.voltage_profile_v)
                volts.push_back({q[0], q[1]});
        electrical.current_points = std::make_unique<gpu::DeviceBuffer<CurrentPoint>>(drive.size());
        electrical.current_points->upload(drive);
        electrical.voltage_points = std::make_unique<gpu::DeviceBuffer<CurrentPoint>>(volts.size());
        electrical.voltage_points->upload(volts);
        electrical.heater_voltage_points =
            std::make_unique<gpu::DeviceBuffer<CurrentPoint>>(scenario.cells.size());

        if (!scenario.electrical_circuit.branches.empty()) {
            validate_circuit(scenario);
            const auto& circuit = scenario.electrical_circuit;
            const int count = int(circuit.branches.size());
            const int n = circuit_unknowns(circuit.nodes, circuit.branches.data(), count);
            electrical.circuit_branches = std::make_unique<gpu::DeviceBuffer<CircuitBranch>>(count);
            electrical.circuit_branches->upload(circuit.branches);
            electrical.circuit_mask = std::make_unique<gpu::DeviceBuffer<int>>(scenario.cells.size());
            std::vector<int> mask(scenario.cells.size(), 0);
            for (const auto& b : circuit.branches)
                if (b.kind == CircuitKind::Battery)
                    mask[b.object] = 1;
            electrical.circuit_mask->upload(mask);
            electrical.circuit_r = std::make_unique<gpu::DeviceBuffer<double>>(count);
            electrical.circuit_emf = std::make_unique<gpu::DeviceBuffer<double>>(count);
            electrical.circuit_i = std::make_unique<gpu::DeviceBuffer<double>>(count);
            electrical.circuit_v = std::make_unique<gpu::DeviceBuffer<double>>(count);
            electrical.circuit_matrix = std::make_unique<gpu::DeviceBuffer<double>>(n * n);
            electrical.circuit_rhs = std::make_unique<gpu::DeviceBuffer<double>>(n);
            electrical.circuit_voltage =
                std::make_unique<gpu::DeviceBuffer<CurrentPoint>>(scenario.cells.size());
        }
    }

    void init_solid_topology_and_materials() {
        std::vector<DeviceVolume> device_volumes;
        device_volumes.reserve(mesh.volumes.size());
        for (const auto& v : mesh.volumes)
            device_volumes.push_back({v.object, v.capacity_j_per_k});
        solid.volumes.upload(device_volumes);
        solid.offsets.upload(mesh.adjacency_offsets);
        solid.adjacency.upload(mesh.adjacency_links);
        solid.object_offsets.upload(mesh.object_offsets);
        solid.interface_offsets.upload(mesh.interface_offsets);
        solid.interface_ids.upload(mesh.interface_links);

        std::vector<Material> host;
        host.reserve(scenario.cells.size());
        int current_offset = 0, voltage_offset = 0;
        for (const auto& c : scenario.cells) {
            ConversionLaw conv = c.conversion;
            if (conv.enabled && conv.thermal_onset_shift_k == 0. &&
                (c.aging_fraction > 0. || conv.initial_plating_fraction > 0.)) {
                conv.thermal_onset_shift_k =
                    compute_thermal_onset_shift_k(conv, c.aging_fraction, conv.initial_plating_fraction);
            }
            host.push_back({c.heat_capacity_j_per_k,
                            c.runaway_energy_j,
                            c.runaway_duration_s,
                            c.damage_onset_k,
                            c.damage_rate_at_onset_per_s,
                            c.damage_temperature_scale_k,
                            1 + c.aging_damage_multiplier * c.aging_fraction,
                            c.isothermal,
                            c.is_battery,
                            c.heat_capacity_law,
                            c.runaway_pulse,
                            boundary_phase(c),
                            c.reaction_kinetics,
                            c.reaction_structure,
                            c.energy_outlet,
                            conv,
                            scenario.gas_model,
                            c.electrical,
                            {electrical.current_points->p ? electrical.current_points->p + current_offset
                                                          : nullptr,
                             static_cast<int>(c.current_profile_a.size())},
                            {electrical.voltage_points->p ? electrical.voltage_points->p + voltage_offset
                                                          : nullptr,
                             static_cast<int>(c.voltage_profile_v.size())}});
            current_offset += static_cast<int>(c.current_profile_a.size());
            voltage_offset += static_cast<int>(c.voltage_profile_v.size());
            if (c.isothermal && c.heat_capacity_law.factor.count)
                throw std::runtime_error("Variable capacity requires finite_volume transfer");
            solid.has_isothermal |= c.isothermal;
            solid.has_spatial |= !c.isothermal;
            solid.has_volatile |= c.conversion.volatile_phase.initial_mass_kg > 0.;
            solid.has_residue_oxidation |= c.conversion.residue_oxidation.rate_per_s > 0.;
        }
        solid.materials.upload(host);
        solid.reference_materials = host;

        std::vector<int> conversion, legacy, shared;
        for (std::size_t i = 0; i < mesh.volumes.size(); ++i)
            (scenario.cells[mesh.volumes[i].object].conversion.enabled ? conversion : legacy)
                .push_back(static_cast<int>(i));
        for (std::size_t i = 0; i < scenario.cells.size(); ++i)
            if (scenario.cells[i].conversion.internal_short_shared_cell)
                shared.push_back(int(i));
        solid.conversion_ids = std::make_unique<gpu::DeviceBuffer<int>>(conversion.size());
        solid.conversion_ids->upload(conversion);
        solid.shared_short_ids = std::make_unique<gpu::DeviceBuffer<int>>(shared.size());
        solid.shared_short_ids->upload(shared);
        solid.shared_short_reserve = std::make_unique<gpu::DeviceBuffer<double>>(scenario.cells.size());
        solid.legacy_ids = std::make_unique<gpu::DeviceBuffer<int>>(legacy.size());
        solid.legacy_ids->upload(legacy);

        if (scenario.gas_model.coupled_gas_films) {
            std::vector<int> ids;
            for (const auto& p : mesh.gas_patches)
                ids.push_back(p.volume);
            std::sort(ids.begin(), ids.end());
            ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
            solid.film_aging_ids = std::make_unique<gpu::DeviceBuffer<int>>(ids.size());
            solid.film_aging_ids->upload(ids);
        }
    }

    void init_gas_domain() {
        if (scenario.gas_model.cpu_local_transport)
            gas.cpu_gas = std::make_unique<LocalGasTransport>(scenario, mesh, gas.mass_mesh);
        if (scenario.gas_model.cuda_kawasaki_transport)
            gas.cuda_gas = std::make_unique<CudaGasTransport>(scenario, mesh, gas.mass_mesh);
        if (scenario.gas_model.split_transport) {
            gas.stage = std::make_unique<gpu::DeviceBuffer<GasState>>(scenario.gas_compartments.size());
            gas.mass_bindings =
                std::make_unique<gpu::DeviceBuffer<MassBinding>>(gas.mass_mesh.bindings.size());
            gas.mass_bindings->upload(gas.mass_mesh.bindings);
            gas.mass_dt = std::make_unique<gpu::DeviceBuffer<double>>(2);
        }
        gas.patches.upload(mesh.gas_patches);

        std::vector<int> aperture_ids;
        std::vector<std::vector<int>> aperture_rows(scenario.gas_channels.size());
        for (std::size_t j = 0; j < mesh.gas_patches.size(); ++j)
            if (mesh.gas_patches[j].channel >= 0) {
                aperture_ids.push_back(static_cast<int>(j));
                aperture_rows[mesh.gas_patches[j].channel].push_back(static_cast<int>(j));
            }
        gas.aperture_patch_ids = std::make_unique<gpu::DeviceBuffer<int>>(aperture_ids.size());
        gas.aperture_patch_ids->upload(aperture_ids);
        gas.aperture_channel_rows = std::make_unique<Incidence>(aperture_rows);

        std::vector<DeviceGas> gas_data;
        gas_data.reserve(scenario.gas_compartments.size());
        for (std::size_t i = 0; i < scenario.gas_compartments.size(); ++i) {
            const auto& g = scenario.gas_compartments[i];
            gas_data.push_back(
                {g.volume_m3, gas_combustion_law(g), gas.mass_mesh.bindings[i].thermal_volume});
        }
        gas.config.upload(gas_data);
    }

    void init_shell_mechanics() {
        mechanics.shell_pressure_a = std::make_unique<gpu::DeviceBuffer<double>>(gas.compartments_a.n);
        mechanics.shell_pressure_b = std::make_unique<gpu::DeviceBuffer<double>>(gas.compartments_a.n);

        std::vector<DeviceChannel> channel_data;
        channel_data.reserve(scenario.gas_channels.size());
        for (const auto& ch : scenario.gas_channels)
            channel_data.push_back({ch.from, ch.to, ch.shell_object, gas_channel_area(scenario, ch),
                                    ch.discharge_coefficient, ch.opening_pressure_pa, ch.outside_pressure_pa,
                                    ch.strength_reference_k, ch.strength_temperature_scale_k, ch.rupture,
                                    ch.opening, ch.shell_thermal_volume});
        initialize_fracture_pixels(channel_data);
        gas.channels.upload(channel_data);

        if (std::any_of(scenario.gas_channels.begin(), scenario.gas_channels.end(),
                        [](const auto& c) { return c.opening.enabled; })) {
            std::vector<DeviceShellPatch> patches(mesh.volumes.size());
            for (std::size_t j = 0; j < scenario.gas_channels.size(); ++j) {
                const auto& ch = scenario.gas_channels[j];
                if (!ch.opening.enabled)
                    continue;
                const auto& panel = scenario.cells[ch.shell_object];
                const auto port = std::find_if(scenario.ports.begin(), scenario.ports.end(),
                                               [&](const auto& p) { return p.id == ch.port_id; });
                const int axis = port->surface[1] - 'x', u = (axis + 1) % 3, v = (axis + 2) % 3;
                for (int k = mesh.object_offsets[ch.shell_object];
                     k < mesh.object_offsets[ch.shell_object + 1]; ++k) {
                    if (ch.shell_thermal_volume >= 0 &&
                        k != mesh.object_offsets[ch.shell_object] + ch.shell_thermal_volume)
                        continue;
                    const auto& tv = mesh.volumes[k];
                    const double center[3]{tv.local_center_m.x, tv.local_center_m.y, tv.local_center_m.z};
                    const double size[3]{tv.size_m.x, tv.size_m.y, tv.size_m.z};
                    patches[k] = {static_cast<int>(j),
                                  shell_seam_fraction(center[u], center[v], size[u], size[v],
                                                      panel.dimensions_m[u], panel.dimensions_m[v],
                                                      ch.opening.seam_width_m)};
                    patches[k].area_m2 = size[u] * size[v];
                    const geometry::Face* physical_face = nullptr;
                    if (panel.control_volumes) {
                        for (const auto& f : panel.control_volumes->faces)
                            if (f.a == k - mesh.object_offsets[ch.shell_object] && f.b < 0 &&
                                f.boundary == port->surface) {
                                physical_face = &f;
                                break;
                            }
                        if (!physical_face)
                            throw std::runtime_error("Rupture has no explicit boundary face");
                        patches[k].area_m2 = physical_face->area_m2;
                        if (ch.opening.seam_width_m > 0)
                            throw std::runtime_error("Curved seam requires an explicit weak-surface mask");
                        patches[k].seam_fraction = 0.;
                    }
                    patches[k].rectangle = opening_rectangle(center[u], center[v], size[u], size[v],
                                                             panel.dimensions_m[u], panel.dimensions_m[v],
                                                             ch.opening.seam_width_m);
                    patches[k].weak_fraction = patches[k].seam_fraction;
                    patches[k].weak_factor = ch.opening.seam_strength_factor;
                    if (ch.opening.valve_radius_m > 0) {
                        if (ch.opening.stochastic_front && patches[k].seam_fraction > 0)
                            throw std::runtime_error(
                                "A local patch cannot declare both a valve and a weak seam");
                        if (physical_face) {
                            if (physical_face->material_axis != 2 || ch.opening.valve_u_m != 0 ||
                                ch.opening.valve_v_m != 0)
                                throw std::runtime_error(
                                    "Curved valve currently requires a centred circular cap valve");
                            const auto& chart = physical_face->chart;
                            const double a = std::min(chart[0], ch.opening.valve_radius_m),
                                         b = std::min(chart[1], ch.opening.valve_radius_m);
                            patches[k].weak_fraction =
                                physical_face->cartesian_cap
                                    ? geometry::disk_rectangle_area(b, physical_face->rectangle) /
                                          physical_face->area_m2
                                    : .5 * (b * b - a * a) * (chart[3] - chart[2]) / physical_face->area_m2;
                        } else
                            patches[k].weak_fraction =
                                clipped_disk_area(size[u], size[v], ch.opening.valve_u_m,
                                                  ch.opening.valve_v_m, ch.opening.valve_radius_m) /
                                patches[k].area_m2;
                        patches[k].weak_factor = ch.opening.valve_pressure_factor;
                    }
                    patches[k].random_key = pixel_mix(
                        ch.opening.rupture_seed ^ pixel_mix(pixel_channel_key(ch.id)) ^
                        pixel_mix(static_cast<std::uint64_t>(k - mesh.object_offsets[ch.shell_object])));
                }
            }
            bool has_plate_front = false;
            for (std::size_t object = 0; object < scenario.cells.size(); ++object) {
                const int begin = mesh.object_offsets[object], end = mesh.object_offsets[object + 1];
                bool grouped = false;
                for (int k = begin; k < end; ++k)
                    grouped |= patches[k].channel >= 0 &&
                               scenario.gas_channels[patches[k].channel].opening.whole_plate;
                if (!grouped)
                    continue;
                has_plate_front = true;
                const auto& panel = scenario.cells[object];
                const auto port = std::find_if(scenario.ports.begin(), scenario.ports.end(), [&](const auto& p) {
                    return p.id == scenario.gas_channels[patches[begin].channel].port_id;
                });
                if (port == scenario.ports.end() || port->surface.size() != 2)
                    throw std::runtime_error("Stochastic plate requires a physical face port");
                const int axis = port->surface[1] - 'x';
                if (!panel.control_volumes && (axis < 0 || axis > 2 || panel.thermal_divisions[axis] != 1))
                    throw std::runtime_error("whole_plate requires one thermal layer through thickness");
                const int u = (axis + 1) % 3, v = (axis + 2) % 3;
                for (int k = begin; k < end; ++k) {
                    if (patches[k].channel < 0)
                        throw std::runtime_error("whole_plate requires a gas channel for every face tile");
                    const auto& ch = scenario.gas_channels[patches[k].channel];
                    if (!ch.opening.whole_plate || !ch.opening.stochastic_front ||
                        ch.opening.stochastic_front !=
                            scenario.gas_channels[patches[begin].channel].opening.stochastic_front ||
                        ch.shell_thermal_volume != k - begin)
                        throw std::runtime_error("whole_plate cannot mix local/legacy rupture on one face");
                    if (panel.control_volumes) {
                        int neighbours = 0;
                        for (const auto& f : panel.control_volumes->faces)
                            if (f.b >= 0) {
                                const int local = k - begin,
                                          other = f.a == local ? f.b : f.b == local ? f.a : -1;
                                if (other < 0)
                                    continue;
                                if (neighbours == 4)
                                    throw std::runtime_error(
                                        "Surface mesh degree exceeds current device adjacency capacity");
                                patches[k].neighbors[neighbours++] = begin + other;
                            }
                        continue;
                    }
                    const auto& a = mesh.volumes[k];
                    const double ac[]{a.local_center_m.x, a.local_center_m.y, a.local_center_m.z};
                    const double as[]{a.size_m.x, a.size_m.y, a.size_m.z};
                    int neighbors = 0;
                    for (int j = begin; j < end; ++j) {
                        if (j == k)
                            continue;
                        const auto& b = mesh.volumes[j];
                        const double bc[]{b.local_center_m.x, b.local_center_m.y, b.local_center_m.z};
                        const double bs[]{b.size_m.x, b.size_m.y, b.size_m.z};
                        const double du = std::abs(ac[u] - bc[u]), dv = std::abs(ac[v] - bc[v]);
                        const bool edge = (std::abs(du - .5 * (as[u] + bs[u])) < 1e-10 &&
                                           dv < .5 * (as[v] + bs[v]) - 1e-10) ||
                                          (std::abs(dv - .5 * (as[v] + bs[v])) < 1e-10 &&
                                           du < .5 * (as[u] + bs[u]) - 1e-10);
                        if (!edge)
                            continue;
                        if (neighbors == 4)
                            throw std::runtime_error("whole_plate requires a conforming planar grid");
                        patches[k].neighbors[neighbors++] = j;
                    }
                }
            }
            if (has_plate_front) {
                std::vector<int> groups{0};
                std::vector<int> group_of(mesh.volumes.size(), -1);
                for (std::size_t object = 0; object < scenario.cells.size();) {
                    const auto& c = scenario.cells[object];
                    std::size_t next = object + 1;
                    const auto active = [&](std::size_t k) {
                        const int p = mesh.object_offsets[k];
                        return patches[p].channel >= 0 &&
                               scenario.gas_channels[patches[p].channel].opening.whole_plate;
                    };
                    if (c.control_volumes && !c.shell_contents_id.empty() && c.id.back() != 'z' &&
                        active(object))
                        while (next < scenario.cells.size()) {
                            const auto& d = scenario.cells[next];
                            if (!d.control_volumes || d.shell_contents_id != c.shell_contents_id ||
                                d.id.back() == 'z' || !active(next))
                                break;
                            if (scenario.gas_channels[patches[mesh.object_offsets[next]].channel]
                                    .opening.stochastic_front !=
                                scenario.gas_channels[patches[mesh.object_offsets[object]].channel]
                                    .opening.stochastic_front)
                                throw std::runtime_error(
                                    "A cylindrical barrel cannot mix fracture integration laws");
                            ++next;
                        }
                    const int begin = mesh.object_offsets[object], end = mesh.object_offsets[next];
                    for (int i = begin; i < end; ++i)
                        group_of[i] = int(groups.size()) - 1;
                    groups.push_back(end);
                    object = next;
                }
                for (const auto& edge : mesh.links) {
                    if (edge.b < 0 || mesh.volumes[edge.a].object == mesh.volumes[edge.b].object ||
                        group_of[edge.a] != group_of[edge.b])
                        continue;
                    const auto attach = [&](int a, int b) {
                        if (patches[a].channel < 0 || patches[b].channel < 0)
                            return;
                        for (int n : patches[a].neighbors)
                            if (n == b)
                                return;
                        for (int& n : patches[a].neighbors)
                            if (n < 0) {
                                n = b;
                                return;
                            }
                        throw std::runtime_error("Curved surface adjacency exceeds four neighbours");
                    };
                    attach(edge.a, edge.b);
                    attach(edge.b, edge.a);
                }
                mechanics.fracture_group_offsets = std::make_unique<gpu::DeviceBuffer<int>>(groups.size());
                mechanics.fracture_group_offsets->upload(groups);
                mechanics.fracture_pressure_snapshot =
                    std::make_unique<gpu::DeviceBuffer<GasState>>(gas.compartments_a.n);
                if (std::any_of(scenario.gas_channels.begin(), scenario.gas_channels.end(),
                                [](const auto& c) { return c.opening.stochastic_front; }))
                    mechanics.fracture_active = std::make_unique<gpu::DeviceBuffer<int>>(1);
                if (mechanics.fracture_active)
                    mechanics.fracture_active->upload({0});
                mechanics.plate_delta = std::make_unique<gpu::DeviceBuffer<double>>(patches.size());
                mechanics.plate_order = std::make_unique<gpu::DeviceBuffer<int>>(patches.size());
                mechanics.plate_clocks =
                    std::make_unique<gpu::DeviceBuffer<ShellDamageState>>(patches.size());
                mechanics.fracture_budget_scale =
                    std::make_unique<gpu::DeviceBuffer<double>>(gas.compartments_a.n);
            }
            mechanics.shell_patches = std::make_unique<gpu::DeviceBuffer<DeviceShellPatch>>(patches.size());
            mechanics.shell_patches->upload(patches);
            mechanics.shell_geometry = patches;
            const auto shell_states = patches.size() + mechanics.fracture_mesh.pixels.size();
            mechanics.shell_damage = std::make_unique<gpu::DeviceBuffer<ShellDamageState>>(shell_states);
            mechanics.shell_next = std::make_unique<gpu::DeviceBuffer<ShellDamageState>>(shell_states);
            mechanics.shell_rates = std::make_unique<gpu::DeviceBuffer<ShellDamageState>>(patches.size());
            if (std::any_of(scenario.gas_channels.begin(), scenario.gas_channels.end(),
                            [](const auto& c) { return c.opening.stochastic_front; })) {
                mechanics.prefix_solid = std::make_unique<gpu::DeviceBuffer<ThermalState>>(solid.state_a.n);
                mechanics.prefix_gas =
                    std::make_unique<gpu::DeviceBuffer<GasState>>(gas.compartments_a.n);
                mechanics.prefix_channels =
                    std::make_unique<gpu::DeviceBuffer<GasChannelState>>(gas.channel_state.n);
                mechanics.prefix_shell =
                    std::make_unique<gpu::DeviceBuffer<ShellDamageState>>(shell_states);
            }
        }

        mechanics.reference_shell_damage.reserve(mesh.volumes.size());
        for (std::size_t i = 0; i < mesh.volumes.size(); ++i) {
            const int object = mesh.volumes[i].object;
            mechanics.reference_shell_damage.push_back(shell_material_damage(
                initial_shell_state(scenario, object, int(i) - mesh.object_offsets[object]), 0.));
        }
    }

    void init_incidence_and_links() {
        std::vector<std::vector<int>> vp(mesh.volumes.size()), gp(scenario.gas_compartments.size()),
            gc(scenario.gas_compartments.size()), gs(scenario.gas_compartments.size()),
            sc(scenario.cells.size());
        for (std::size_t j = 0; j < mesh.gas_patches.size(); ++j) {
            vp[mesh.gas_patches[j].volume].push_back(static_cast<int>(j));
            gp[mesh.gas_patches[j].compartment].push_back(static_cast<int>(j));
        }
        for (std::size_t j = 0; j < scenario.gas_channels.size(); ++j) {
            const auto& c = scenario.gas_channels[j];
            gc[c.from].push_back(static_cast<int>(j));
            if (c.to >= 0)
                gc[c.to].push_back(static_cast<int>(j));
            if (c.rupture)
                sc[c.shell_object].push_back(static_cast<int>(j));
        }
        for (std::size_t j = 0; j < mesh.volumes.size(); ++j) {
            if (gas.mass_mesh.source_gas[j] >= 0)
                gs[gas.mass_mesh.source_gas[j]].push_back(static_cast<int>(j));
        }
        gas.volume_patches = std::make_unique<Incidence>(vp);
        gas.patches_rows = std::make_unique<Incidence>(gp);
        gas.channels_rows = std::make_unique<Incidence>(gc);
        gas.sources_rows = std::make_unique<Incidence>(gs);
        mechanics.shell_channels_rows = std::make_unique<Incidence>(sc);

        std::vector<int> starts{0};
        std::vector<ProfilePoint> points;
        for (const auto& b : scenario.boundaries) {
            for (const auto& p : b.temperature_profile)
                points.push_back({p[0], p[1]});
            starts.push_back(static_cast<int>(points.size()));
        }
        solid.profile_offsets.upload(starts);
        solid.profile_points = std::make_unique<gpu::DeviceBuffer<ProfilePoint>>(points.size());
        solid.profile_points->upload(points);

        std::vector<double> constants;
        std::vector<DeviceLink> device_links;
        std::vector<ConnectivityLaw> unique_laws;
        std::map<decltype(law_key(ConnectivityLaw{})), int> law_ids;
        std::array<std::vector<int>, 4> edge_groups;
        for (const auto& e : mesh.links) {
            const auto& l = e.law;
            bool fixed = l.kind == TransitionKind::Constant && l.damage_rate_at_onset_per_s == 0 &&
                         l.endpoint_damage_weight == 0 && l.active_conductance_w_per_k == 0 &&
                         e.initial.damage == 0 && e.initial.phase == EdgePhase::Low &&
                         e.initial.l_m == l.l_low_m;
            constants.push_back(fixed ? l.background_conductance_w_per_k * e.weight : -1);
            const int kind = fixed                                        ? 0
                             : l.kind == TransitionKind::DirectedGeometry ? 1
                             : l.kind == TransitionKind::StateGeometry    ? 2
                                                                          : 3;
            edge_groups[kind].push_back(static_cast<int>(device_links.size()));
            int law_id = -1;
            if (!fixed) {
                auto [entry, inserted] = law_ids.emplace(law_key(l), static_cast<int>(unique_laws.size()));
                law_id = entry->second;
                if (inserted)
                    unique_laws.push_back(l);
            }
            device_links.push_back({e.a, e.b, e.interface_index, law_id, e.weight,
                                    e.series_resistance_k_per_w, e.boundary_temperature_k, e.maximum_g,
                                    e.boundary_index, e.geometry_axis, e.series_resistance_a_k_per_w});
        }
        solid.constant_g.upload(constants);
        solid.links.upload(device_links);
        solid.laws = std::make_unique<gpu::DeviceBuffer<ConnectivityLaw>>(unique_laws.size());
        solid.laws->upload(unique_laws);
        for (int k = 0; k < 4; ++k) {
            solid.edge_ids[k] = std::make_unique<gpu::DeviceBuffer<int>>(edge_groups[k].size());
            solid.edge_ids[k]->upload(edge_groups[k]);
        }
    }

  public:
    // --- Stage execution & domain orchestration methods ---
    template <int Kind>
    void evaluate_edges(RuntimeParameters runtime, double time, const ThermalState* field,
                        const InterfaceState* previous, const double* interval) {
        const auto& ids = *solid.edge_ids[Kind];
        if (!ids.n)
            return;
        edge_kernel<Kind><<<work_blocks(ids.n), step.work_threads>>>(
            ids.n, ids.p, solid.links.p, previous, solid.edge_next.p, field, runtime, interval, solid.flux.p,
            solid.constant_g.p, solid.laws->p, device_time(time), solid.profile_offsets.p,
            solid.profile_points->p, solid.volumes.p, solid.materials.p);
    }
    void propose_edges(RuntimeParameters runtime, double time) {
        evaluate_edges<0>(runtime, time, solid.state_a.p, solid.edge_state.p, step.dt.p);
        evaluate_edges<1>(runtime, time, solid.state_a.p, solid.edge_state.p, step.dt.p);
        evaluate_edges<2>(runtime, time, solid.state_a.p, solid.edge_state.p, step.dt.p);
        evaluate_edges<3>(runtime, time, solid.state_a.p, solid.edge_state.p, step.dt.p);
        if (solid.local_heat_transport && solid.flux.n)
            check(cudaMemsetAsync(solid.flux.p, 0, solid.flux.n * sizeof(double)),
                  "MC heat replaces explicit flux");
    }
    void solve_electrical(double time, double horizon, PhysicsModules modules) {
        if (electrical.objects.n)
            electrical_kernel<<<electrical.objects.n, 128>>>(
                electrical.objects.n, electrical.objects.p, solid.object_offsets.p,
                electrical.edge_offsets.p, solid.volumes.p, solid.materials.p, solid.state_a.p,
                {electrical.offsets.p, electrical.adjacency.p}, electrical.edges.p, electrical.g.p,
                electrical.sigma.p, electrical.diagonal.p, electrical.r.p, electrical.z.p, electrical.p.p,
                electrical.ap.p, electrical.potential_a.p, electrical.potential_b.p, electrical.power.p,
                electrical.state_a.p, electrical.state_b.p, device_time(time), horizon,
                electrical.circuit_mask ? electrical.circuit_mask->p : nullptr, modules);
        if (electrical.circuit_branches)
            circuit_kernel<<<1, 1>>>(scenario.electrical_circuit.nodes, electrical.circuit_branches->p,
                                     int(electrical.circuit_branches->n), electrical.circuit_r->p,
                                     electrical.circuit_emf->p, electrical.circuit_matrix->p,
                                     electrical.circuit_rhs->p, electrical.circuit_i->p,
                                     electrical.circuit_v->p, electrical.circuit_voltage->p,
                                     solid.materials.p, electrical.state_a.p, electrical.state_b.p,
                                     solid.macro_cells.p, horizon, modules);
    }
    void equilibrate(ThermalState* field, GasState* g, double speed) {
        if (gas.compartments_a.n)
            mixture_equilibrium_kernel<<<work_blocks(gas.compartments_a.n), step.work_threads>>>(
                gas.compartments_a.n, gas.mass_bindings->p, gas.config.p, solid.volumes.p,
                solid.materials.p, field, g, scenario.gas_model, speed);
    }
    void aggregate() {
        macro_kernel<<<scenario.cells.size(), 128>>>(solid.volumes.p, solid.materials.p, solid.state_a.p,
                                                     solid.object_offsets.p, solid.macro_cells.p);
        if (solid.macro_edges.n)
            interface_macro_kernel<<<solid.macro_edges.n, 128>>>(
                solid.macro_edges.n, solid.links.p, solid.edge_state.p, solid.interface_offsets.p,
                solid.interface_ids.p, solid.macro_edges.p);
        check(cudaGetLastError(), "CUDA aggregate launch");
    }

    // Defined in modular stage / lifecycle fragments:
    void initialize_heat_colors();
    void apply_local_heat(double time, const RuntimeParameters&);
    void build_device_batch(double time, double safety, const RuntimeParameters&,
                            const std::vector<HeatingProtocolState>&);
    void select_solid_step(double time, double cap, double safety, const RuntimeParameters&);
    void apply_step_floor(double cap);
    void propose_gas_transport(double time);
    void select_gas_step(double time, double safety, const RuntimeParameters&);
    void propose_processes(double time, const RuntimeParameters&);
    void propose_local_chemistry(double time, const RuntimeParameters&);
    void gather_solid_candidate(double time, const RuntimeParameters&);
    void gather_candidate(double time, const RuntimeParameters&);
    double close_and_validate_candidate(double time, const RuntimeParameters&);
    std::string failed_gas_report(double time, double step_dt) const;
    double prepare_split_step(double time, double cap, double safety, const RuntimeParameters&);
    bool prepare_fracture_candidate(double time, double& cap, double safety, double retry_floor,
                                    const RuntimeParameters&);
    void prepare_thermal_candidate(double time, const RuntimeParameters&);
    double prepare_cuda_mass_candidate(double time, const RuntimeParameters&);
    double prepare_cpu_mass_candidate(double time, const RuntimeParameters&);
    bool prepare_explicit_mass_candidate(double time, double& cap, double safety, double retry_floor,
                                         const RuntimeParameters&, double& accepted_dt);
    void begin_prefix_inputs();
    void initialize_fracture_pixels(std::vector<DeviceChannel>&);
    PixelView pixel_view();
    void apply_fracture_pixels(double, const RuntimeParameters&, ThermalState*, GasState*, GasChannelState*);
    void restore_prefix_inputs() noexcept;
    void apply_leading_shell(double time, const RuntimeParameters&, ThermalState* field = nullptr,
                             GasState* g = nullptr, GasChannelState* channel_states = nullptr);
};
