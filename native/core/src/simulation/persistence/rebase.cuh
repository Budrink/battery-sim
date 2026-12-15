// Explicit conservative remapping between unvented geometries.
// Included by the owning .cu translation unit; not a standalone header.

void CudaSolver::rebase_unvented_from(const CudaSolver& source, const std::vector<GasRemap>& map) {
    const auto& old = *source.impl_;
    auto& p = *impl_;
    if (old.solid.thermal_mc || p.solid.thermal_mc)
        throw std::runtime_error("MC thermal graph rebase requires an explicit random-stream remap");
    if (old.scenario.gas_model.directional_inertia || p.scenario.gas_model.directional_inertia)
        throw std::runtime_error("Gas graph rebase requires an explicit directional-memory remap");
    if (old.step.prepared || p.step.prepared || old.mechanics.prefix_inputs_active || old.gas.cpu_gas ||
        p.gas.cpu_gas || !old.scenario.gas_model.cuda_network_transport ||
        !p.scenario.gas_model.cuda_network_transport)
        throw std::runtime_error("Unvented rebase requires committed deterministic CUDA networks");
    std::vector<GasState> original;
    old.gas.compartments_a.download(original);
    std::vector<GasChannelState> previous;
    old.gas.channel_state.download(previous);
    for (std::size_t i = 0; i < previous.size(); ++i)
        if (old.scenario.gas_channels[i].rupture &&
            (previous[i].open || previous[i].opening_fraction != 0. || previous[i].transferred_kg != 0.))
            throw std::runtime_error("Cannot rebase gas geometry after a rupture");
    std::vector<GasState> gas(p.gas.compartments_a.n);
    std::vector<double> original_pressure, pressure(gas.size());
    old.mechanics.shell_pressure_a->download(original_pressure);
    std::vector<double> fractions(original.size()), volumes(gas.size());
    for (const auto& e : map) {
        if (e.from >= original.size() || e.to >= gas.size() || !std::isfinite(e.fraction) ||
            e.fraction <= 0. || e.fraction > 1. + 1e-10)
            throw std::runtime_error("Invalid gas remap fraction");
        const auto& a = old.scenario.gas_compartments[e.from];
        const auto& b = p.scenario.gas_compartments[e.to];
        if (a.owner_cell != b.owner_cell || a.thermal_cell != b.thermal_cell ||
            a.thermal_volume != b.thermal_volume ||
            (a.thermal_cell >= 0 && (a.id != b.id || e.fraction != 1.)))
            throw std::runtime_error("Gas remap changes local solid binding");
        fractions[e.from] += e.fraction;
        volumes[e.to] += e.fraction * a.volume_m3;
        pressure[e.to] += e.fraction * a.volume_m3 * original_pressure[e.from];
        auto& g = gas[e.to];
        const auto& v = original[e.from];
        const double f = e.fraction;
        g.mass_kg += f * v.mass_kg;
        g.energy_j += f * v.energy_j;
        g.chemical_j += f * v.chemical_j;
        g.oxidizer_kg += f * v.oxidizer_kg;
        g.consumed_oxidizer_kg += f * v.consumed_oxidizer_kg;
        g.released_energy_j += f * v.released_energy_j;
        g.vapor_kg += f * v.vapor_kg;
        g.latent_j += f * v.latent_j;
        g.free_volume_m3 += f * v.free_volume_m3;
        g.ambient_mass_out_kg += f * v.ambient_mass_out_kg;
        g.ambient_energy_out_j += f * v.ambient_energy_out_j;
        g.ambient_chemical_out_j += f * v.ambient_chemical_out_j;
        g.ambient_oxidizer_out_kg += f * v.ambient_oxidizer_out_kg;
        g.ambient_gross_in_kg += f * v.ambient_gross_in_kg;
        g.ambient_gross_out_kg += f * v.ambient_gross_out_kg;
        g.ambient_entropy_j_k += f * v.ambient_entropy_j_k;
    }
    for (double f : fractions)
        if (std::abs(f - 1.) > 1e-10)
            throw std::runtime_error("Gas remap loses source inventory");
    for (std::size_t i = 0; i < gas.size(); ++i) {
        const auto& c = p.scenario.gas_compartments[i];
        auto& g = gas[i];
        if (std::abs(volumes[i] - c.volume_m3) > 1e-10 * c.volume_m3 + 1e-16 || g.mass_kg <= 0.)
            throw std::runtime_error("Gas remap does not cover receiver volume");
        pressure[i] /= volumes[i];
        g.temperature_k = p.scenario.gas_model.reference_temperature_k +
                          g.energy_j / (g.mass_kg * p.scenario.gas_model.cv_j_per_kg_k);
        g.pressure_pa =
            g.mass_kg * p.scenario.gas_model.specific_r_j_per_kg_k * g.temperature_k / g.free_volume_m3;
    }
    // Direct one-to-one nodes (especially LTE pores) retain every derived bit.
    for (const auto& e : map)
        if (e.fraction == 1. &&
            old.scenario.gas_compartments[e.from].id == p.scenario.gas_compartments[e.to].id &&
            old.scenario.gas_compartments[e.from].volume_m3 == p.scenario.gas_compartments[e.to].volume_m3) {
            gas[e.to] = original[e.from];
            pressure[e.to] = original_pressure[e.from];
        }
    std::vector<GasChannelState> channels;
    p.gas.channel_state.download(channels);
    for (std::size_t j = 0; j < p.scenario.gas_channels.size(); ++j) {
        const auto& c = p.scenario.gas_channels[j];
        if (c.id.rfind("void-face-", 0) == 0)
            continue;
        for (std::size_t i = 0; i < old.scenario.gas_channels.size(); ++i)
            if (old.scenario.gas_channels[i].id == c.id) {
                channels[j] = previous[i];
                break;
            }
    }
    checkpoint::Writer w;
    const bool peltier_mode=std::any_of(p.scenario.cells.begin(),p.scenario.cells.end(),
        [](const auto& cell){return cell.electrical.enabled && has_peltier_entropy_law(cell.electrical);});
    if(peltier_mode){w.text("cuda-state-v12");w.vector(peltier_electrical_laws(p.scenario));}
    const bool rc_mode=std::any_of(p.scenario.cells.begin(),p.scenario.cells.end(),
        [](const auto& cell){return cell.electrical.enabled && has_rc_relaxation_law(cell.electrical);});
    if(rc_mode){w.text("cuda-state-v11");w.vector(rc_electrical_laws(p.scenario));}
    const bool stochastic=std::any_of(p.scenario.cells.begin(),p.scenario.cells.end(),
        [](const auto& cell){return cell.conversion.internal_short_degradation_limited;});
    if(stochastic){w.text("cuda-state-v10");w.vector(stochastic_short_laws(p.scenario));}
    bool short_mode=false, independent_energy=false, shared_mode=false;
    std::vector<int> shared_laws;
    std::vector<double> charge_laws, short_laws;
    for (const auto& cell:p.scenario.cells) {
        const auto& c=cell.conversion;short_mode|=c.internal_short_enabled;
        independent_energy |= c.full_charge_energy_j >= 0.;
        shared_mode |= c.internal_short_shared_cell;
        shared_laws.push_back(int(c.internal_short_shared_cell));
        charge_laws.push_back(c.full_charge_energy_j);
        short_laws.insert(short_laws.end(),{double(c.internal_short_enabled),c.internal_short_onset,
                                          c.internal_short_full,c.internal_short_time_s});
    }
    w.text(shared_mode ? "cuda-state-v9" : independent_energy ? "cuda-state-v8" : short_mode ? "cuda-state-v7" : "cuda-state-v5");
    if (short_mode || independent_energy) w.vector(short_laws);
    if (independent_energy) w.vector(charge_laws);
    if (shared_mode) w.vector(shared_laws);
    const auto copy = [&](const auto& buffer, std::size_t expected) {
        if (buffer.n != expected)
            throw std::runtime_error("Gas rebase changed solid mesh");
        using T = std::remove_pointer_t<decltype(buffer.p)>;
        std::vector<T> v;
        buffer.download(v);
        w.vector(v);
    };
    if (old.solid.state_a.n != p.solid.state_a.n)
        throw std::runtime_error("Gas rebase changed solid mesh");
    if (peltier_mode)
        copy(old.solid.state_a, p.solid.state_a.n);
    else if (stochastic) {
        std::vector<ThermalState> field;
        old.solid.state_a.download(field);
        std::vector<StochasticThermalBytes> v10(field.size());
        for (std::size_t i = 0; i < field.size(); ++i)
            std::memcpy(v10[i].data(), &field[i], v10[i].size());
        w.vector(v10);
    } else {
        std::vector<ThermalState> field;
        old.solid.state_a.download(field);
        std::vector<LegacyThermalBytes> legacy(field.size());
        for (std::size_t i = 0; i < field.size(); ++i)
            std::memcpy(legacy[i].data(), &field[i], legacy[i].size());
        w.vector(legacy);
    }
    copy(old.solid.edge_state, p.solid.edge_state.n);
    w.vector(gas);
    w.vector(channels);
    if (old.mechanics.shell_damage && p.mechanics.shell_damage)
        copy(*old.mechanics.shell_damage, p.mechanics.shell_damage->n);
    else if (!old.mechanics.shell_damage && !p.mechanics.shell_damage)
        w.vector(std::vector<ShellDamageState>{});
    else
        throw std::runtime_error("Gas rebase changed shell mesh");
    if (old.electrical.state_a.n != p.electrical.state_a.n)
        throw std::runtime_error("Gas rebase changed solid mesh");
    if (peltier_mode)
        copy(old.electrical.state_a, p.electrical.state_a.n);
    else if (rc_mode) {
        std::vector<ElectricalState> elec;
        old.electrical.state_a.download(elec);
        std::vector<RcElectricalBytes> v11(elec.size());
        for (std::size_t i = 0; i < elec.size(); ++i)
            std::memcpy(v11[i].data(), &elec[i], v11[i].size());
        w.vector(v11);
    } else {
        std::vector<ElectricalState> elec;
        old.electrical.state_a.download(elec);
        std::vector<LegacyElectricalBytes> legacy_elec(elec.size());
        for (std::size_t i = 0; i < elec.size(); ++i)
            std::memcpy(legacy_elec[i].data(), &elec[i], legacy_elec[i].size());
        w.vector(legacy_elec);
    }
    copy(old.electrical.potential_a, p.electrical.potential_a.n);
    // Deterministic network has no stochastic clocks to retain across new
    // edges. Fresh adapter clocks/caches are explicit; no hidden RNG re-seed.
    w.text(p.gas.cuda_gas ? p.gas.cuda_gas->save_state() : std::string{});
    w.pod(p.solid.thermal_mc);
    w.pod(p.solid.heat_seed);
    w.pod(p.solid.heat_sequence);
    w.vector(pressure);
    restore_state(w.finish());
}
