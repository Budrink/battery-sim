// Transport clocks, momentum memory and restart validation.
// Included by the owning .cu translation unit; not a standalone header.

std::string CudaGasTransport::save_state() const {
    const auto& p = *impl_;
    if(p.regions)throw std::runtime_error("Regional candidate checkpoint is not qualified; start a fresh run");
    std::vector<kg::Clock> clocks(p.committed.n);
    if (!clocks.empty())
        checked(cudaMemcpy(clocks.data(), p.committed.p, clocks.size() * sizeof(kg::Clock),
                           cudaMemcpyDeviceToHost));
    checkpoint::Writer w;
    w.text(p.global_endpoint ? "gas-switchable-v20-global-endpoint" : "gas-switchable-v17");
    w.pod(bool(p.memory_committed));
    w.pod(p.model.colored_kawasaki_transport);
    if (p.global_endpoint) {
        w.text(GlobalGasRuntime::method_revision());
        w.pod(p.model.global_endpoint_max_stages);
        w.pod(p.model.global_endpoint_strata);
        w.pod(p.model.global_endpoint_accuracy_factor);
        w.pod(p.global_endpoint->fingerprint);
        // Reserved pair-prototype fields in the archived v20 global format.
        // The unqualified pair transport is not installed in this core.
        w.pod(int(0)); w.pod(int(4096)); w.pod(false);
    }
    w.pod(p.model.kawasaki_max_transport_sweeps);
    w.pod(p.model.kawasaki_map_bank_partitions);w.pod(p.model.kawasaki_map_draws);
    w.pod(p.bank_fingerprint);
    std::uint64_t epoch=0;
    checked(cudaMemcpy(&epoch,p.map_committed.p,sizeof(epoch),cudaMemcpyDeviceToHost));w.pod(epoch);
    w.vector(clocks);
    if (p.memory_committed) {
        w.pod(p.model.dynamic_viscosity_pa_s);
        w.text(p.momentum_geometry);
        w.vector(directional_memory());
    }
    w.pod(bool(p.walls));
    if (p.walls) {
        w.text(p.walls->geometry);
        w.vector(p.walls->state());
    }
    return w.finish();
}
void CudaGasTransport::restore_state(const std::string& bytes) {
    auto& p = *impl_;
    if(p.regions)throw std::runtime_error("Regional candidate requires a fresh trajectory");
    checkpoint::Reader r(bytes);
    const auto version = r.text();
    // v14 uses mixed-precision probability quadrature and coarse MC/local R3
    // splitting. State layout and random draw domains are unchanged; a v13
    // restart preserves its state, but subsequent trajectories can differ.
    // v15 replaces global MC mixing with local conservative matching/star
    // updates. Restart inventories remain compatible, trajectories need recheck.
    const bool global_version = version == "gas-switchable-v20-global-endpoint";
    if (global_version != bool(p.global_endpoint))
        throw std::runtime_error("Global endpoint core changed; start a fresh trajectory");
    const bool statistical_maps = global_version || version == "gas-switchable-v17";
    const bool bounded_sweeps = statistical_maps || version == "gas-switchable-v16";
    const bool accepted_moment = bounded_sweeps || version == "gas-switchable-v15" || version == "gas-switchable-v14" || version == "gas-switchable-v13";
    const bool moment_matched = accepted_moment || version == "gas-switchable-v12";
    const bool map_sweeps = moment_matched || version == "gas-switchable-v11";
    const bool kinetic_clock = map_sweeps || version == "gas-switchable-v10";
    const bool boltzmann_clock = kinetic_clock || version == "gas-switchable-v9";
    const bool walls_version = boltzmann_clock || version == "gas-switchable-v8";
    const bool proposal_clock = walls_version || version == "gas-switchable-v7";
    const bool face_averages =
        proposal_clock || version == "gas-switchable-v6" || version == "gas-switchable-v5";
    const bool current = face_averages || version == "gas-switchable-v4";
    if (!current && version != (p.memory_committed ? "gas-momentum-v3" : "gas-clocks-v1"))
        throw std::runtime_error("Unsupported gas restart version");
    if (current && r.pod<bool>() != bool(p.memory_committed))
        throw std::runtime_error("Gas momentum restart mismatch");
    const bool colored = current ? r.pod<bool>() : false;
    if (global_version) {
        const auto method = r.text();
        const int stages = r.pod<int>(), strata = r.pod<int>();
        const double accuracy = r.pod<double>();
        const auto fingerprint = r.pod<std::uint64_t>();
        if (method != GlobalGasRuntime::method_revision() ||
            stages != p.model.global_endpoint_max_stages || strata != p.model.global_endpoint_strata ||
            accuracy != p.model.global_endpoint_accuracy_factor || fingerprint != p.global_endpoint->fingerprint)
            throw std::runtime_error("Global endpoint method, budget or symbolic topology mismatch");
        const int pair_stages = r.pod<int>(), pair_strata = r.pod<int>();
        const bool pair_double = r.pod<bool>();
        if (pair_stages != 0 || pair_strata != 4096 || pair_double)
            throw std::runtime_error("Unqualified pair-prototype checkpoint is not supported");
    }
    const int sweep_budget = bounded_sweeps ? r.pod<int>() : 1;
    if (sweep_budget != p.model.kawasaki_max_transport_sweeps)
        throw std::runtime_error("Gas restart transport-sweep budget mismatch");
    std::uint64_t map_epoch=0;
    if(statistical_maps) {
        const int partitions=r.pod<int>(),draws=r.pod<int>();const auto fingerprint=r.pod<std::uint64_t>();
        map_epoch=r.pod<std::uint64_t>();
        if(partitions!=p.model.kawasaki_map_bank_partitions || draws!=p.model.kawasaki_map_draws ||
           fingerprint!=p.bank_fingerprint)
            throw std::runtime_error("Gas restart statistical map bank mismatch");
    } else if(p.bank_count)
        throw std::runtime_error("Gas checkpoint predates statistical maps; start a new run or use legacy map scheduling");
    if (p.mc_only && !colored)
        throw std::runtime_error("Deterministic gas checkpoint cannot resume as an MC run; start a new run");
    if (colored && !can_switch_transport())
        throw std::runtime_error("Checkpoint requires switchable gas transport");
    auto clocks = r.vector<kg::Clock>(p.committed.n);
    // v13 matches the ACCEPTED mass moment, including specific Boltzmann weight.
    // Keep physical inventories/momentum, but not old-generator RNG history.
    if (!accepted_moment && colored)
        for (auto& clock : clocks)
            clock = {};
    for (const auto& clock : clocks)
        if (clock.initialized && (!std::isfinite(clock.hazard) || clock.hazard < 0.))
            throw std::runtime_error("Invalid gas proposal clock");
    std::vector<gas_direction::Memory> memory;
    if (p.memory_committed) {
        if (r.pod<double>() != p.model.dynamic_viscosity_pa_s || r.text() != p.momentum_geometry)
            throw std::runtime_error("Gas directional memory law mismatch");
        if (walls_version)
            memory = r.vector<gas_direction::Memory>(p.edges.n);
        else if (face_averages) {
            struct LegacyMemory {
                double flow_kg_s, kinetic_j, face_flow_kg_s;
            };
            for (const auto& m : r.vector<LegacyMemory>(p.edges.n))
                memory.push_back({m.flow_kg_s, m.kinetic_j, m.face_flow_kg_s});
        } else {
            // Old checkpoints only stored the last accepted momentum flow.
            // Seed the missing average from it; never reinterpret raw layout.
            struct LegacyMemory {
                double flow_kg_s, kinetic_j;
            };
            const auto old = r.vector<LegacyMemory>(p.edges.n);
            for (const auto& m : old)
                memory.push_back({m.flow_kg_s, m.kinetic_j, m.flow_kg_s});
        }
        for (const auto& m : memory)
            if (!std::isfinite(m.flow_kg_s) || !std::isfinite(m.face_flow_kg_s) ||
                !std::isfinite(m.kinetic_j) || m.kinetic_j < 0. || !std::isfinite(m.arrival_x) ||
                !std::isfinite(m.arrival_y) || !std::isfinite(m.arrival_z) || m.arrival_owner < -1 ||
                m.arrival_owner >= int(p.nodes.n) ||
                (m.arrival_owner >= 0 && std::abs(m.arrival_x * m.arrival_x + m.arrival_y * m.arrival_y +
                                                  m.arrival_z * m.arrival_z - 1.) > 1e-10) ||
                (m.flow_kg_s == 0. && m.kinetic_j != 0.))
                throw std::runtime_error("Invalid gas directional memory state");
    }
    const bool has_walls = walls_version ? r.pod<bool>() : false;
    if (has_walls != bool(p.walls))
        throw std::runtime_error("Gas wall restart mode mismatch");
    std::vector<WallHistory> wall_history;
    if (has_walls) {
        if (r.text() != p.walls->geometry)
            throw std::runtime_error("Gas wall restart geometry/loss mismatch");
        wall_history = r.vector<WallHistory>(p.edges.n);
        for (const auto& h : wall_history)
            if (!std::isfinite(h.clock.hazard) || h.clock.hazard < 0. ||
                !std::isfinite(h.cumulative.heat_j) || h.cumulative.heat_j < 0. ||
                !std::isfinite(gk::dot(h.cumulative.impulse, h.cumulative.impulse)))
                throw std::runtime_error("Invalid gas wall restart state");
    }
    r.finish();
    // Validate every size before changing ANY committed device state.
    if (clocks.size() != p.committed.n || (p.memory_committed && memory.size() != p.edges.n))
        throw std::runtime_error("Gas restart state count mismatch");
    if (p.memory_committed) {
        p.memory_committed->upload(memory);
        p.memory_candidate->upload(memory);
    }
    if (p.walls) {
        p.walls->committed.upload(wall_history);
        p.walls->candidate.upload(wall_history);
    }
    p.committed.upload(clocks);
    p.candidate.upload(clocks);
    p.map_committed.upload({map_epoch});p.map_candidate.upload({map_epoch});
    p.model.colored_kawasaki_transport = colored;
    p.batch_control.upload({batched_gas::Control{}});
}
