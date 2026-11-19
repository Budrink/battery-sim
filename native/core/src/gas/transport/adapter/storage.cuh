// GPU ownership, topology upload and adapter construction.
// Included by the owning .cu translation unit; not a standalone header.

struct CudaGasTransport::Impl {
    std::vector<std::string> node_names, channel_names;
    GasModel model;
    bool mc_only = false;
    kg::Settings settings;
    int colors = 0;
    int launch_threads = 256, launch_blocks = 0;
    bool separate_window = true;
    DeviceArray<Binding> bindings;
    DeviceArray<kg::Node> nodes;
    DeviceArray<GasCombustionLaw> combustion;
    std::unique_ptr<DeviceArray<GasAmbientBoundary>> ambient;
    bool has_combustion = false;
    std::unique_ptr<FilmAdapter> films;
    std::unique_ptr<WallAdapter> walls;
    std::unique_ptr<GlobalEndpointAdapter> global_endpoint;
    std::unique_ptr<RegionAdapter> regions;
    std::unique_ptr<ForcedVentilation> forced;
    DeviceArray<kg::Edge> edges;
    DeviceArray<kg::Clock> committed, candidate;
    std::unique_ptr<DeviceArray<gas_direction::Direction>> directions;
    std::unique_ptr<DeviceArray<gas_direction::Memory>> memory_committed, memory_candidate;
    std::unique_ptr<DeviceArray<gas_direction::Arrival>> arrivals;
    std::string momentum_geometry;
    std::unique_ptr<DeviceArray<int>> ids, offsets, map_order, active_maps;
    std::unique_ptr<DeviceArray<int>> bank_ids, bank_offsets;
    DeviceArray<std::uint64_t> map_committed{1}, map_candidate{1};
    int bank_count=0,bank_slots=0;
    std::uint64_t bank_fingerprint=0;
    DeviceArray<int> error{1};
    std::unique_ptr<DeviceArray<int>> adjacency, adjacency_offsets;
    std::unique_ptr<DeviceArray<kg::Node>> scratch;
    std::unique_ptr<DeviceArray<batched_gas::Proposal>> proposals;
    std::unique_ptr<DeviceArray<batched_gas::Budget>> budgets;
    std::unique_ptr<DeviceArray<batched_gas::AverageState>> average_a, average_b;
    std::unique_ptr<DeviceArray<batched_gas::MixSolveState>> mix_work;
    DeviceArray<batched_gas::Control> batch_control{1};
    Impl(const Scenario& s, const ThermalMesh& mesh, const MassMesh& mass)
        : model(s.gas_model), bindings(s.gas_compartments.size()), nodes(bindings.n), combustion(bindings.n),
          edges(s.gas_channels.size()), committed(edges.n), candidate(edges.n) {
        forced = std::make_unique<ForcedVentilation>(s);
        mc_only = s.settings.monte_carlo_only;
        // Diagnostic scheduling override only: no changes to model clocks or
        // tolerances. The launcher still checks cooperative residency.
        if (const char* value = std::getenv("BATTERY_GAS_CUDA_BLOCKS")) {
            launch_blocks = std::stoi(value);
            if (launch_blocks < 1 || launch_blocks > batched_gas::Control::maximum_blocks)
                throw std::invalid_argument("BATTERY_GAS_CUDA_BLOCKS must be 1..128 (subject to GPU residency)");
        }
        if (const char* value = std::getenv("BATTERY_GAS_FUSED_WINDOW"))
            separate_window = std::stoi(value) == 0;
        if (const char* value = std::getenv("BATTERY_GAS_CUDA_THREADS")) {
            launch_threads = std::stoi(value);
            if (launch_threads != 64 && launch_threads != 128 && launch_threads != 256)
                throw std::invalid_argument("BATTERY_GAS_CUDA_THREADS must be 64, 128 or 256");
            if (!launch_blocks) throw std::invalid_argument("Thread override needs BATTERY_GAS_CUDA_BLOCKS");
        }
        model.minimum_step_s = s.settings.minimum_dt_s;
        if (model.kinetic_angular_connectivity && !model.directional_inertia)
            throw std::runtime_error("Kinetic angular connectivity requires directional momentum memory");
        if (!std::isfinite(model.diagnostic_wall_loss_mean) || model.diagnostic_wall_loss_mean > 1. ||
            (model.diagnostic_wall_loss_mean >= 0. && !model.kinetic_angular_connectivity))
            throw std::runtime_error("Diagnostic wall loss requires gaussian connectivity and mean in [0,1]");
        if (model.diagnostic_wall_loss_mean >= 0.)
            walls = std::make_unique<WallAdapter>(WallAdapter::layout(s, mesh, mass));
        if (model.directional_inertia &&
            (!(std::isfinite(model.dynamic_viscosity_pa_s) && model.dynamic_viscosity_pa_s > 0.) ||
             !(model.cuda_network_transport && model.averaged_network_transport)))
            throw std::runtime_error("Momentum requires positive viscosity and averaged CUDA transport");
        if (model.directional_inertia) {
            std::vector<gas_direction::Direction> orientation;
            nlohmann::json geometry = nlohmann::json::array();
            for (const auto& c : s.gas_channels) {
                const auto& d = c.flow_direction;
                const double length = std::hypot(d.x, d.y, d.z);
                if (!std::isfinite(length) || length <= 0. || !std::isfinite(c.inertial_length_m) ||
                    c.inertial_length_m <= 0.)
                    throw std::runtime_error(
                        "Momentum needs signed direction and physical inertial length for " + c.id);
                orientation.push_back({d.x / length, d.y / length, d.z / length, c.inertial_length_m});
                geometry.push_back({c.from, c.to, d.x / length, d.y / length, d.z / length,
                                    c.inertial_length_m, c.discharge_coefficient,
                                    c.hydraulic_resistance_factor});
                if (c.stencil_weight != 1.)
                    geometry.push_back({"stencil_weight", c.stencil_weight});
            }
            // Scalar ambient exchange has no momentum/kinetic-energy port.
            // Do not silently lose that energy: use explicit reservoir edges.
            for (const auto& g : s.gas_compartments)
                if (g.ambient.enabled)
                    throw std::runtime_error(
                        "Momentum needs explicit reservoir channels, not scalar ambient exchange");
            if (model.kinetic_angular_connectivity)
                geometry.push_back({"angular_closure", "gaussian-half-range-v1"});
            momentum_geometry = geometry.dump();
            directions = std::make_unique<DeviceArray<gas_direction::Direction>>(edges.n);
            directions->upload(orientation);
            memory_committed = std::make_unique<DeviceArray<gas_direction::Memory>>(edges.n);
            memory_candidate = std::make_unique<DeviceArray<gas_direction::Memory>>(edges.n);
            arrivals = std::make_unique<DeviceArray<gas_direction::Arrival>>(nodes.n);
        }
        if (model.reactive_transit && (!model.averaged_network_transport || !model.cuda_network_transport ||
                                       (model.coupled_gas_films && !model.joint_gas_surface_mixing)))
            throw std::runtime_error("Reactive transit requires averaged CUDA transport and joint gas films");
        if (model.cuda_network_transport)
            model.cuda_batched_transport = true;
        if (model.coupled_gas_films && !model.cuda_network_transport)
            throw std::runtime_error("Coupled gas contacts require the conservative CUDA network backend");
        settings.cv = model.cv_j_per_kg_k;
        settings.R = model.specific_r_j_per_kg_k;
        if (s.has_gas_mixing_connectivity)
            settings.mixing_connectivity = s.gas_mixing_connectivity;
        settings.mixing_connectivity.endpoint_a = settings.mixing_connectivity.endpoint_b =
            s.gas_surface_connectivity;
        if (model.coupled_gas_films)
            films = std::make_unique<FilmAdapter>(film_layout(s, mesh, mass));
        settings.vapor_fuel_heat_j_kg = model.vapor_fuel_heat_j_kg;
        settings.thermal_stirring_coefficient = model.thermal_stirring_coefficient;
        settings.mixing_length_cap_m = model.mixing_length_cap_m;
        settings.thermal_stirring_length_m = model.thermal_stirring_length_m;
        settings.packet_fraction = model.kawasaki_packet_fraction;
        if (model.kawasaki_max_transport_sweeps < 1 || model.kawasaki_max_transport_sweeps > 256)
            throw std::runtime_error("kawasaki_max_transport_sweeps must be 1..256");
        if(model.kawasaki_map_bank_partitions<0 || model.kawasaki_map_bank_partitions>128 ||
           model.kawasaki_map_draws<1 || model.kawasaki_map_draws>4096)
            throw std::runtime_error("Invalid statistical map bank controls");
        map_committed.upload({0});map_candidate.upload({0});
        settings.tail_atol_pa = model.kawasaki_tail_atol_pa;
        settings.tail_rtol = model.kawasaki_tail_rtol;
        kg::Network topology;
        topology.settings = settings;
        std::vector<Binding> binding;
        std::vector<GasCombustionLaw> chemistry;
        for (std::size_t i = 0; i < bindings.n; ++i) {
            const auto& g = s.gas_compartments[i];
            Binding b;
            b.solid = mass.bindings[i].thermal_volume;
            node_names.push_back(g.id);
            chemistry.push_back(gas_combustion_law(g));
            has_combustion |= g.reaction_rate_per_s > 0.;
            if (b.solid >= 0) {
                const auto& v = mesh.volumes[b.solid];
                const auto& c = s.cells[v.object];
                if (c.heat_capacity_law.factor.count)
                    throw std::runtime_error("CUDA gas adapter requires temperature-independent "
                                             "material capacity; refusing a silent approximation");
                b.capacity = v.capacity_j_per_k;
                b.fraction = b.capacity / c.heat_capacity_j_per_k;
                b.conversion = c.conversion;
            }
            binding.push_back(b);
            topology.initial.push_back(
                {g.initial_mass_kg, g.initial_mass_kg * settings.cv * g.initial_temperature_k, g.volume_m3, 0,
                 g.initial_chemical_j, g.initial_mass_kg * g.initial_oxidizer_mass_fraction});
        }
        for (const auto& c : s.gas_channels) {
            channel_names.push_back(c.id);
            if (c.to < 0)
                throw std::runtime_error(
                    "CUDA gas adapter requires finite receiving volumes, not an external sink");
            topology.edges.push_back(
                {c.from, c.to, 0, c.discharge_coefficient, c.mixing_length_m, c.mixing_axis});
            topology.edges.back().hydraulic_resistance_factor = c.hydraulic_resistance_factor;
            topology.edges.back().stencil_weight = c.stencil_weight;
            const int a = mass.bindings[c.from].thermal_volume, b = mass.bindings[c.to].thermal_volume;
            topology.edges.back().molecular_mixing = internal_porous_mixing(
                model.free_gas_response_only, c.rupture, a >= 0 ? int(mesh.volumes[a].object) : -1,
                b >= 0 ? int(mesh.volumes[b].object) : -1);
        }
        kg::schedule(topology);
        if(const char* value=std::getenv("BATTERY_GAS_REGION_SIZE")) {
            int size=std::stoi(value);
            if(size<1||size>8||model.directional_inertia||model.global_endpoint_max_stages||
               model.kawasaki_max_transport_sweeps!=1||
               !model.cuda_network_transport||!model.colored_kawasaki_transport)
                throw std::runtime_error("Regional candidate needs size 1..8, colored CUDA MC, one sweep, no Sik/global endpoint");
            // The explicit regional mode owns one coarse coloring; no statistical map bank.
            model.kawasaki_map_bank_partitions=0;
            regions=std::make_unique<RegionAdapter>(s,mass,topology,size);
        }
        if(model.kawasaki_map_bank_partitions && !topology.edges.empty()) {
            const auto bank=gas_sampling::build_map_bank(topology,model.kawasaki_map_bank_partitions,model.kawasaki_seed);
            bank_count=int(bank.offsets.size())-1;bank_slots=bank.slots;bank_fingerprint=bank.fingerprint;
            bank_ids=std::make_unique<DeviceArray<int>>(bank.edges.size());bank_ids->upload(bank.edges);
            bank_offsets=std::make_unique<DeviceArray<int>>(bank.offsets.size());bank_offsets->upload(bank.offsets);
        }
        bindings.upload(binding);
        combustion.upload(chemistry);
        edges.upload(topology.edges);
        if (model.global_endpoint_max_stages) {
            if (!model.colored_kawasaki_transport || !model.cuda_batched_transport ||
                !model.implicit_network_mixing)
                throw std::runtime_error("Global endpoint requires colored MC and the surface-mixing split");
            global_endpoint = std::make_unique<GlobalEndpointAdapter>(
                s, settings, topology.edges, std::getenv("BATTERY_GLOBAL_ENDPOINT_SYMBOLIC"));
        }
        if (std::any_of(s.gas_compartments.begin(), s.gas_compartments.end(),
                        [](const auto& g) { return g.ambient.enabled; })) {
            std::vector<GasAmbientBoundary> boundaries;
            for (const auto& g : s.gas_compartments)
                boundaries.push_back(g.ambient);
            ambient = std::make_unique<DeviceArray<GasAmbientBoundary>>(boundaries.size());
            ambient->upload(boundaries);
        }
        colors = topology.colors.size();
        std::vector<int> order, starts{0};
        for (const auto& color : topology.colors) {
            order.insert(order.end(), color.begin(), color.end());
            starts.push_back(order.size());
        }
        ids = std::make_unique<DeviceArray<int>>(order.size());
        map_order = std::make_unique<DeviceArray<int>>(std::max(colors,model.kawasaki_map_draws));
        active_maps = std::make_unique<DeviceArray<int>>(colors);
        ids->upload(order);
        offsets = std::make_unique<DeviceArray<int>>(starts.size());
        offsets->upload(starts);
        if (model.cuda_batched_transport) {
            std::vector<std::vector<int>> neighbors(nodes.n);
            for (int e = 0; e < int(topology.edges.size()); ++e) {
                neighbors[topology.edges[e].a].push_back(e);
                neighbors[topology.edges[e].b].push_back(e);
            }
            std::vector<int> flat, offset{0};
            for (const auto& row : neighbors) {
                flat.insert(flat.end(), row.begin(), row.end());
                offset.push_back(flat.size());
            }
            adjacency = std::make_unique<DeviceArray<int>>(flat.size());
            adjacency->upload(flat);
            adjacency_offsets = std::make_unique<DeviceArray<int>>(offset.size());
            adjacency_offsets->upload(offset);
            scratch = std::make_unique<DeviceArray<kg::Node>>(nodes.n);
            proposals = std::make_unique<DeviceArray<batched_gas::Proposal>>(edges.n);
            budgets = std::make_unique<DeviceArray<batched_gas::Budget>>(nodes.n);
            if (model.averaged_network_transport && !mc_only) {
                average_a = std::make_unique<DeviceArray<batched_gas::AverageState>>(nodes.n);
                average_b = std::make_unique<DeviceArray<batched_gas::AverageState>>(nodes.n);
            }
            // Local MC contact sweeps also use finite-wall scratch, but never
            // invoke the implicit solver when that backend is selected.
            if (model.implicit_network_mixing || model.cuda_network_transport)
                mix_work = std::make_unique<DeviceArray<batched_gas::MixSolveState>>(
                    nodes.n + (model.joint_gas_surface_mixing ? mesh.volumes.size() : 0));
        }
    }
};
