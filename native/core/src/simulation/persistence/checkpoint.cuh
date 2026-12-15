// Committed-state serialization and validated restoration.
// Included by the owning .cu translation unit; not a standalone header.

using LegacyThermalBytes = std::array<unsigned char, offsetof(ThermalState, internal_short_hazard)>;
using StochasticThermalBytes = std::array<unsigned char, offsetof(ThermalState, reversible_energy_j)>;
static_assert(sizeof(LegacyThermalBytes) + 2 * sizeof(double) == sizeof(StochasticThermalBytes));
static_assert(sizeof(StochasticThermalBytes) + sizeof(double) == sizeof(ThermalState));

using LegacyElectricalBytes = std::array<unsigned char, offsetof(ElectricalState, polarization_current_a)>;
using RcElectricalBytes = std::array<unsigned char, offsetof(ElectricalState, coulomb_soc)>;
static_assert(sizeof(LegacyElectricalBytes) + 4 * sizeof(double) == sizeof(RcElectricalBytes));
static_assert(sizeof(RcElectricalBytes) + 3 * sizeof(double) == sizeof(ElectricalState));

std::vector<double> peltier_electrical_laws(const Scenario& scenario) {
    std::vector<double> laws;
    const bool any_soc_r = std::any_of(scenario.cells.begin(), scenario.cells.end(),
        [](const auto& cell) { return cell.electrical.enabled && has_soc_impedance_law(cell.electrical); });
    for (const auto& cell : scenario.cells) {
        const auto& e = cell.electrical;
        laws.push_back(e.enabled ? e.entropic_v_per_k : 0.);
        laws.push_back(e.enabled ? e.initial_soc_fraction : .5);
        laws.push_back(e.enabled ? double(e.entropic_soc_response.count) : 0.);
        if (e.enabled)
            for (int k = 0; k < e.entropic_soc_response.count; ++k) {
                laws.push_back(e.entropic_soc_response.temperature_k[k]);
                laws.push_back(e.entropic_soc_response.value[k]);
            }
        if (any_soc_r) {
            laws.push_back(e.enabled ? double(e.soc_log_response.count) : 0.);
            if (e.enabled)
                for (int k = 0; k < e.soc_log_response.count; ++k) {
                    laws.push_back(e.soc_log_response.temperature_k[k]);
                    laws.push_back(e.soc_log_response.value[k]);
                }
        }
    }
    return laws;
}
std::vector<double> rc_electrical_laws(const Scenario& scenario) {
    std::vector<double> laws;
    laws.reserve(2 * scenario.cells.size());
    for (const auto& cell : scenario.cells) {
        laws.push_back(cell.electrical.enabled ? cell.electrical.polarization_resistance_fraction : 0.);
        laws.push_back(cell.electrical.enabled ? cell.electrical.polarization_tau_s : 0.);
    }
    return laws;
}
std::vector<std::uint64_t> stochastic_short_laws(const Scenario& scenario) {
    std::vector<std::uint64_t> laws;
    for (const auto& cell : scenario.cells) {
        laws.push_back(cell.conversion.internal_short_degradation_limited);
        laws.push_back(internal_short_cell_key(cell.id, cell.conversion.internal_short_seed));
    }
    return laws;
}
std::string CudaSolver::save_state() const {
    const auto& p = *impl_;
    if (p.step.prepared || p.mechanics.prefix_inputs_active || p.gas.cpu_gas)
        throw std::runtime_error("Restart requires committed CUDA state");
    checkpoint::Writer w;
    bool short_mode = false, independent_energy = false, shared_mode = false;
    std::vector<int> shared_laws;
    std::vector<double> charge_laws;
    std::vector<double> short_laws;
    for (const auto& cell : p.scenario.cells) {
        const auto& c = cell.conversion;
        short_mode |= c.internal_short_enabled;
        independent_energy |= c.full_charge_energy_j >= 0.;
        shared_mode |= c.internal_short_shared_cell;
        shared_laws.push_back(int(c.internal_short_shared_cell));
        charge_laws.push_back(c.full_charge_energy_j);
        short_laws.insert(short_laws.end(), {double(c.internal_short_enabled), c.internal_short_onset,
                                             c.internal_short_full, c.internal_short_time_s});
    }
    const bool peltier_mode = std::any_of(p.scenario.cells.begin(), p.scenario.cells.end(),
        [](const auto& cell) {
            return cell.electrical.enabled &&
                   (has_peltier_entropy_law(cell.electrical) || has_soc_impedance_law(cell.electrical));
        });
    if (peltier_mode) {
        w.text("cuda-state-v12");
        w.vector(peltier_electrical_laws(p.scenario));
    }
    const bool rc_mode = std::any_of(p.scenario.cells.begin(), p.scenario.cells.end(),
        [](const auto& cell) { return cell.electrical.enabled && has_rc_relaxation_law(cell.electrical); });
    if (rc_mode) {
        w.text("cuda-state-v11");
        w.vector(rc_electrical_laws(p.scenario));
    }
    const bool stochastic = std::any_of(p.scenario.cells.begin(), p.scenario.cells.end(),
        [](const auto& cell) { return cell.conversion.internal_short_degradation_limited; });
    if (stochastic) {
        w.text("cuda-state-v10");
        w.vector(stochastic_short_laws(p.scenario));
    }
    w.text(shared_mode ? "cuda-state-v9" : independent_energy ? "cuda-state-v8"
           : short_mode ? "cuda-state-v7" : "cuda-state-v6");
    if (short_mode || independent_energy)
        w.vector(short_laws);
    if (independent_energy)
        w.vector(charge_laws);
    if (shared_mode)
        w.vector(shared_laws);
    const auto save = [&](const auto& buffer) {
        using T = std::remove_pointer_t<decltype(buffer.p)>;
        std::vector<T> values;
        buffer.download(values);
        w.vector(values);
    };
    if (peltier_mode)
        save(p.solid.state_a);
    else if (stochastic) {
        std::vector<ThermalState> field;
        p.solid.state_a.download(field);
        std::vector<StochasticThermalBytes> v10(field.size());
        for (std::size_t i = 0; i < field.size(); ++i)
            std::memcpy(v10[i].data(), &field[i], v10[i].size());
        w.vector(v10); // byte-compatible v10..v11 field layout
    } else {
        std::vector<ThermalState> field;
        p.solid.state_a.download(field);
        std::vector<LegacyThermalBytes> legacy(field.size());
        for (std::size_t i = 0; i < field.size(); ++i)
            std::memcpy(legacy[i].data(), &field[i], legacy[i].size());
        w.vector(legacy); // byte-compatible v2..v9 field layout
    }
    save(p.solid.edge_state);
    save(p.gas.compartments_a);
    save(p.gas.channel_state);
    if (p.mechanics.shell_damage)
        save(*p.mechanics.shell_damage);
    else
        w.vector(std::vector<ShellDamageState>{});
    if (peltier_mode)
        save(p.electrical.state_a);
    else if (rc_mode) {
        std::vector<ElectricalState> elec;
        p.electrical.state_a.download(elec);
        std::vector<RcElectricalBytes> v11(elec.size());
        for (std::size_t i = 0; i < elec.size(); ++i)
            std::memcpy(v11[i].data(), &elec[i], v11[i].size());
        w.vector(v11); // byte-compatible v11 electrical layout
    } else {
        std::vector<ElectricalState> elec;
        p.electrical.state_a.download(elec);
        std::vector<LegacyElectricalBytes> legacy_elec(elec.size());
        for (std::size_t i = 0; i < elec.size(); ++i)
            std::memcpy(legacy_elec[i].data(), &elec[i], legacy_elec[i].size());
        w.vector(legacy_elec); // byte-compatible v2..v10 electrical layout
    }
    save(p.electrical.potential_a);
    w.text(p.gas.cuda_gas ? p.gas.cuda_gas->save_state() : std::string{});
    w.pod(p.solid.thermal_mc);
    w.pod(p.solid.heat_seed);
    w.pod(p.solid.heat_sequence);
    save(*p.mechanics.shell_pressure_a);
    return w.finish();
}
void CudaSolver::restore_state(const std::string& bytes) {
    impl_->step.batch.reset();
    auto& p = *impl_;
    if (p.gas.cpu_gas)
        throw std::runtime_error("CPU transport restart is unsupported");
    checkpoint::Reader r(bytes);
    auto version = r.text();
    const bool peltier_mode = version == "cuda-state-v12";
    const bool expected_peltier = std::any_of(p.scenario.cells.begin(), p.scenario.cells.end(),
        [](const auto& cell) {
            return cell.electrical.enabled &&
                   (has_peltier_entropy_law(cell.electrical) || has_soc_impedance_law(cell.electrical));
        });
    const auto expected_peltier_laws = peltier_electrical_laws(p.scenario);
    if (peltier_mode != expected_peltier ||
        (peltier_mode && r.vector<double>(expected_peltier_laws.size()) != expected_peltier_laws))
        throw std::runtime_error("Electrical Peltier checkpoint law differs; start from initial state");
    if (peltier_mode)
        version = r.text();
    const bool rc_mode = version == "cuda-state-v11";
    const bool expected_rc = std::any_of(p.scenario.cells.begin(), p.scenario.cells.end(),
        [](const auto& cell) { return cell.electrical.enabled && has_rc_relaxation_law(cell.electrical); });
    if (rc_mode != expected_rc ||
        (rc_mode && r.vector<double>(2 * p.scenario.cells.size()) != rc_electrical_laws(p.scenario)))
        throw std::runtime_error("Electrical RC checkpoint law differs; start from initial state");
    if (rc_mode)
        version = r.text();
    const bool stochastic = version == "cuda-state-v10";
    const bool expected_stochastic = std::any_of(p.scenario.cells.begin(), p.scenario.cells.end(),
        [](const auto& cell) { return cell.conversion.internal_short_degradation_limited; });
    if (stochastic != expected_stochastic ||
        (stochastic && r.vector<std::uint64_t>(2 * p.scenario.cells.size()) != stochastic_short_laws(p.scenario)))
        throw std::runtime_error("Stochastic short checkpoint law/seed/identity differs; start from initial state");
    if (stochastic)
        version = r.text();
    const bool shared_mode = version == "cuda-state-v9";
    const bool independent_energy = version == "cuda-state-v8" || shared_mode;
    const bool independent_short = version == "cuda-state-v7" || independent_energy;
    bool short_mode = false, energy_mode = false, expected_shared = false;
    std::vector<int> shared_laws;
    std::vector<double> charge_laws;
    std::vector<double> short_laws;
    for (const auto& cell : p.scenario.cells) {
        const auto& c = cell.conversion;
        short_mode |= c.internal_short_enabled;
        energy_mode |= c.full_charge_energy_j >= 0.;
        expected_shared |= c.internal_short_shared_cell;
        shared_laws.push_back(int(c.internal_short_shared_cell));
        charge_laws.push_back(c.full_charge_energy_j);
        short_laws.insert(short_laws.end(), {double(c.internal_short_enabled), c.internal_short_onset,
                                             c.internal_short_full, c.internal_short_time_s});
    }
    if (independent_energy != energy_mode || independent_short != (short_mode || energy_mode) ||
        (independent_short && r.vector<double>(short_laws.size()) != short_laws))
        throw std::runtime_error("Internal short checkpoint law differs; start from initial state");
    if (independent_energy && r.vector<double>(charge_laws.size()) != charge_laws)
        throw std::runtime_error("Electrical energy checkpoint law differs; start from initial state");
    if (shared_mode != expected_shared || (shared_mode && r.vector<int>(shared_laws.size()) != shared_laws))
        throw std::runtime_error("Shared-cell short checkpoint law differs; start from initial state");
    const bool mixture_volume_v2 = independent_short || version == "cuda-state-v6";
    const bool gated_chemistry = mixture_volume_v2 || version == "cuda-state-v5";
    if (!gated_chemistry)
        for (const auto& cell : p.scenario.cells)
            if (cell.conversion.enabled)
                throw std::runtime_error("Restart predates R1-gated R2 chemistry; restart this experiment from initial state");
    if (!mixture_volume_v2)
        for (const auto& binding : p.gas.mass_mesh.bindings)
            if (binding.reactant_density > 0.)
                throw std::runtime_error("Restart predates R1/R2 occupied-volume separation; restart this experiment from initial state");
    const bool pressure_history = gated_chemistry || version == "cuda-state-v4";
    const bool heat_history = pressure_history || version == "cuda-state-v3";
    if (version != "cuda-state-v2" && !heat_history)
        throw std::runtime_error("Unsupported CUDA restart version");
    std::vector<ThermalState> field(p.solid.state_a.n);
    if (peltier_mode)
        field = r.vector<ThermalState>(p.solid.state_a.n);
    else if (stochastic) {
        const auto v10 = r.vector<StochasticThermalBytes>(p.solid.state_a.n);
        for (std::size_t i = 0; i < field.size(); ++i)
            std::memcpy(&field[i], v10[i].data(), v10[i].size());
    } else {
        const auto legacy = r.vector<LegacyThermalBytes>(p.solid.state_a.n);
        for (std::size_t i = 0; i < field.size(); ++i)
            std::memcpy(&field[i], legacy[i].data(), legacy[i].size());
    }
    for (std::size_t object = 0; object < p.scenario.cells.size(); ++object) {
        const auto& c = p.scenario.cells[object];
        if (!c.conversion.internal_short_degradation_limited)
            continue;
        const double threshold = internal_short_threshold(internal_short_cell_key(c.id, c.conversion.internal_short_seed));
        const double hazard = field[p.mesh.object_offsets[object]].internal_short_hazard;
        for (int i = p.mesh.object_offsets[object]; i < p.mesh.object_offsets[object + 1]; ++i)
            if (!std::isfinite(field[i].internal_short_hazard) || field[i].internal_short_hazard < 0. ||
                field[i].internal_short_hazard > threshold || field[i].internal_short_threshold != threshold ||
                field[i].internal_short_hazard != hazard)
                throw std::runtime_error("Invalid stochastic short clock in checkpoint");
    }
    auto edges = r.vector<InterfaceState>(p.solid.edge_state.n);
    auto gas = r.vector<GasState>(p.gas.compartments_a.n);
    auto channels = r.vector<GasChannelState>(p.gas.channel_state.n);
    auto shell = r.vector<ShellDamageState>(p.mechanics.shell_damage ? p.mechanics.shell_damage->n : 0);
    std::vector<ElectricalState> electrical(p.electrical.state_a.n);
    for (std::size_t object = 0; object < electrical.size() && object < p.scenario.cells.size(); ++object)
        electrical[object].coulomb_soc = initial_electrical_soc(p.scenario.cells[object]);
    if (peltier_mode) {
        electrical = r.vector<ElectricalState>(p.electrical.state_a.n);
        for (const auto& e : electrical)
            if (!std::isfinite(e.coulomb_soc) || e.coulomb_soc < 0. || e.coulomb_soc > 1.)
                throw std::runtime_error("Invalid electrical SOC state in checkpoint");
    } else if (rc_mode) {
        const auto v11 = r.vector<RcElectricalBytes>(p.electrical.state_a.n);
        for (std::size_t i = 0; i < electrical.size(); ++i)
            std::memcpy(&electrical[i], v11[i].data(), v11[i].size());
    } else {
        const auto legacy_elec = r.vector<LegacyElectricalBytes>(p.electrical.state_a.n);
        for (std::size_t i = 0; i < electrical.size(); ++i)
            std::memcpy(&electrical[i], legacy_elec[i].data(), legacy_elec[i].size());
    }
    if (rc_mode) {
        for (const auto& e : electrical)
            if (!std::isfinite(e.polarization_current_a) || !std::isfinite(e.polarization_voltage_v) ||
                !std::isfinite(e.polarization_energy_j) || e.polarization_energy_j < 0.)
                throw std::runtime_error("Invalid electrical RC state in checkpoint");
    }
    auto potential = r.vector<double>(p.electrical.potential_a.n);
    const auto transport = r.text();
    const bool mc = heat_history ? r.pod<bool>() : false;
    const auto seed = heat_history ? r.pod<std::uint64_t>() : 20261110ULL;
    const auto sequence = heat_history ? r.pod<std::uint64_t>() : 0ULL;
    std::vector<double> load;
    if (pressure_history)
        load = r.vector<double>(p.gas.compartments_a.n);
    else
        for (const auto& g : gas)
            load.push_back(g.pressure_pa);
    for (double pressure : load)
        if (!std::isfinite(pressure) || pressure < 0.)
            throw std::runtime_error("Invalid shell pressure history");
    r.finish();
    if (p.scenario.settings.monte_carlo_only && !mc)
        throw std::runtime_error("Deterministic heat checkpoint cannot resume as an MC run; start a new run");
    if (mc)
        p.initialize_heat_colors();
    for (const auto& v : field)
        if (!std::isfinite(v.temperature_k) || v.temperature_k <= 0. || !std::isfinite(v.stored_energy_j) ||
            !std::isfinite(v.reversible_energy_j))
            throw std::runtime_error("Invalid thermal restart state");
    for (const auto& v : gas)
        if (!std::isfinite(v.temperature_k) || v.temperature_k <= 0. || !std::isfinite(v.mass_kg) ||
            v.mass_kg <= 0.)
            throw std::runtime_error("Invalid gas restart state");
    if (bool(p.gas.cuda_gas) != !transport.empty())
        throw std::runtime_error("Restart gas backend mismatch");
    if (p.gas.cuda_gas)
        p.gas.cuda_gas->restore_state(transport);
    p.step.prepared = false;
    p.solid.thermal_mc = mc;
    p.solid.heat_seed = seed;
    p.solid.heat_sequence = sequence;
    p.solid.state_a.upload(field);
    p.solid.state_b.upload(field);
    p.solid.edge_state.upload(edges);
    p.solid.edge_next.upload(edges);
    p.gas.compartments_a.upload(gas);
    p.gas.compartments_b.upload(gas);
    p.mechanics.shell_pressure_a->upload(load);
    p.mechanics.shell_pressure_b->upload(load);
    p.gas.channel_state.upload(channels);
    p.gas.channel_next.upload(channels);
    if (p.mechanics.shell_damage) {
        p.mechanics.shell_damage->upload(shell);
        p.mechanics.shell_next->upload(shell);
    }
    p.electrical.state_a.upload(electrical);
    p.electrical.state_b.upload(electrical);
    p.electrical.potential_a.upload(potential);
    p.electrical.potential_b.upload(potential);
    p.step.profiling = {};
    p.step.cached_interface_scale = p.step.cached_ambient_scale = p.step.cached_safety = -1.;
    p.aggregate();
}
