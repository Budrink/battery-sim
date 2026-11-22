// Initial inventories, reset and explicit ignition commands.
// Included by the owning .cu translation unit; not a standalone header.

void CudaSolver::reset() {
    auto& p = *impl_;
    p.batch.reset();
    p.prepared = false;
    p.heat_sequence = 0;
    p.profiling = {};
    std::vector<ThermalState> state;
    p.materials.upload(p.reference_materials);
    if (p.cuda_gas)
        p.cuda_gas->reset();
    for (const auto& v : p.mesh.volumes) {
        ThermalState s;
        s.temperature_k = v.initial_temperature_k;
        s.damage = shell_material_damage(
            initial_shell_state(p.scenario, v.object,
                                static_cast<int>(state.size()) - p.mesh.object_offsets[v.object]),
            0.);
        s.stored_energy_j = thermal_energy(p.scenario.cells[v.object].heat_capacity_law, v.capacity_j_per_k,
                                           s.temperature_k, s.damage);
        const auto& c = p.scenario.cells[v.object];
        s.chemical_energy_remaining_j = c.runaway_energy_j * v.capacity_j_per_k / c.heat_capacity_j_per_k;
        if (s.damage >= (c.runaway_pulse.profile == RunawayProfile::Kinetic
                             ? c.reaction_kinetics.activation_damage
                             : 1.)) {
            if (p.scenario.cells[v.object].is_battery) {
                s.mode = CellMode::Runaway;
                s.runaway_started_s = 0;
            } else
                s.mode = CellMode::Spent;
        }
        if (c.runaway_pulse.profile == RunawayProfile::Kinetic)
            refresh_reaction(c.reaction_kinetics, c.reaction_structure, s, s.chemical_energy_remaining_j, 1.);
        if (c.conversion.enabled) {
            const double fraction = v.capacity_j_per_k / c.heat_capacity_j_per_k;
            const double mass = c.conversion.mass_kg * fraction;
            if(c.conversion.internal_short_degradation_limited)
                s.internal_short_threshold=internal_short_threshold(
                    internal_short_cell_key(c.id,c.conversion.internal_short_seed));
            s.healthy_charged_kg = mass * c.conversion.initial_charged_fraction;
            s.degraded_mass_kg = mass * c.conversion.initial_precursor_fraction;
            s.activated_kg = s.degraded_mass_kg + s.healthy_charged_kg;
            // Energy stored BEFORE the modeled experiment is initial reserve,
            // not electrical work received during this trajectory.
            s.precursor_charge_energy_j = s.healthy_charged_kg * charge_energy_per_kg(c.conversion);
            s.reactant_kg = mass - s.activated_kg;
            s.liquid_kg = c.conversion.volatile_phase.initial_mass_kg * fraction;
            const double cap = conversion_capacity(c.conversion, s, v.capacity_j_per_k, fraction);
            s.stored_energy_j = v.capacity_j_per_k * p.scenario.gas_model.reference_temperature_k +
                                cap * (s.temperature_k - p.scenario.gas_model.reference_temperature_k);
            refresh_conversion(c.conversion, s, v.capacity_j_per_k / c.heat_capacity_j_per_k, 1.);
        }
        state.push_back(s);
    }
    p.state_a.upload(state);
    if (p.electrical_objects.n) {
        p.electrical_potential_a.upload(p.electrical_mesh.initial_potential);
        p.electrical_power.upload(std::vector<double>(p.electrical_power.n, 0.));
    }
    std::vector<ElectricalState> init_electrical(p.scenario.cells.size());
    for (std::size_t object = 0; object < p.scenario.cells.size(); ++object)
        init_electrical[object].coulomb_soc = initial_electrical_soc(p.scenario.cells[object]);
    p.electrical_a.upload(init_electrical);
    p.electrical_b.upload(init_electrical);
    std::vector<GasState> gas;
    for (const auto& c : p.scenario.gas_compartments) {
        GasState g;
        g.mass_kg = c.initial_mass_kg;
        g.temperature_k = c.initial_temperature_k;
        g.chemical_j = c.initial_chemical_j;
        g.oxidizer_kg = c.initial_mass_kg * c.initial_oxidizer_mass_fraction;
        g.energy_j = g.mass_kg * p.scenario.gas_model.cv_j_per_kg_k *
                     (g.temperature_k - p.scenario.gas_model.reference_temperature_k);
        g.free_volume_m3 = c.volume_m3;
        g.pressure_pa =
            g.mass_kg * p.scenario.gas_model.specific_r_j_per_kg_k * g.temperature_k / c.volume_m3;
        gas.push_back(g);
    }
    p.gas_a.upload(gas);
    p.channel_state.upload(std::vector<GasChannelState>(p.channels.n));
    if (p.scenario.gas_model.split_transport)
        p.equilibrate(p.state_a.p, p.gas_a.p, 1.);
    if (p.gas_a.n)
        shell_pressure_history_kernel<<<p.work_blocks(p.gas_a.n), p.work_threads>>>(
            p.gas_a.n, p.gas_a.p, nullptr, p.shell_pressure_a->p, 0., 0.);
    std::vector<InterfaceState> edges;
    for (const auto& e : p.mesh.links)
        edges.push_back(e.initial);
    p.edge_state.upload(edges);
    p.dt.upload({0});
    if (p.shell_patches) {
        std::vector<ShellDamageState> damage;
        for (const auto& v : p.mesh.volumes)
            damage.push_back(initial_shell_state(
                p.scenario, v.object, static_cast<int>(damage.size()) - p.mesh.object_offsets[v.object]));
        damage.resize(p.shell_damage->n);
        for (const auto& b : p.fracture_mesh.bindings) {
            const double w=b.area/p.fracture_mesh.pixels[b.pixel].area;
            auto& d=damage[p.volumes.n+b.pixel];
            d.bulk+=w*damage[b.thermal].bulk;d.seam=d.bulk;
            d.thermal+=w*damage[b.thermal].thermal;
        }
        for (std::size_t i=p.volumes.n;i<damage.size();++i) {
            damage[i].bulk=std::clamp(damage[i].bulk,0.,1.);
            damage[i].seam=damage[i].bulk;
            damage[i].thermal=std::clamp(damage[i].thermal,0.,1.);
        }
        p.shell_damage->upload(damage);
        p.shell_next->upload(damage);
        shell_aperture_kernel<<<p.work_blocks(p.channels.n), p.work_threads>>>(
            p.channels.n, p.channels.p, p.object_offsets.p, p.shell_patches->p, p.shell_damage->p,
            p.channel_state.p, 0., p.dt.p);
        if (p.fracture_pixels) {
            const auto view=p.pixel_view();
            pixel_sample_kernel<<<p.work_blocks(view.count),p.work_threads>>>(view,p.gas_a.p,p.mechanical_pressure());
            pixel_channel_kernel<<<p.work_blocks(p.channels.n),p.work_threads>>>(p.channels.n,view,p.channel_state.p,0.);
        }
    }
    p.propose_edges(RuntimeParameters{}, 0);
    std::swap(p.edge_state.p, p.edge_next.p);
    check(cudaGetLastError(), "CUDA reset");
    p.aggregate();
}
void CudaSolver::ignite(std::size_t object, int local_volume, double time) {
    impl_->batch.reset();
    discard_step();
    if (!impl_->scenario.cells.at(object).is_battery)
        throw std::runtime_error("Cannot ignite a passive material");
    auto& p = *impl_;
    int begin = p.mesh.object_offsets.at(object), end = p.mesh.object_offsets.at(object + 1);
    if (local_volume >= 0) {
        begin += local_volume;
        end = begin + 1;
    }
    ignition_kernel<<<p.work_blocks(end - begin), p.work_threads>>>(p.state_a.p, p.volumes.p, p.materials.p,
                                                                    begin, end, time);
    check(cudaGetLastError(), "CUDA ignition");
    p.aggregate();
}
