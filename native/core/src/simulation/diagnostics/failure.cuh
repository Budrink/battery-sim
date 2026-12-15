// Failure-only readback: no extra transfers or kernels on successful steps.
// Keep the inequalities identical to validate_candidate_kernel.
std::string CudaSolver::Impl::failed_gas_report(double time, double step_dt) const {
    std::vector<GasState> failed, previous;
    gas.compartments_b.download(failed);
    gas.compartments_a.download(previous);
    std::vector<MassBinding> bindings;
    std::vector<ThermalState> solids;
    gas.mass_bindings->download(bindings);
    solid.state_b.download(solids);
    std::ostringstream report;
    report.precision(17);
    report << "; t=" << time << "; dt=" << step_dt;
    std::size_t count = 0;
    const auto values = [&](const GasState& g) {
        report << "{T_K=" << g.temperature_k << ",P_Pa=" << g.pressure_pa << ",mass_kg=" << g.mass_kg
               << ",energy_J=" << g.energy_j << ",chemical_J=" << g.chemical_j
               << ",oxygen_kg=" << g.oxidizer_kg << ",vapor_kg=" << g.vapor_kg << ",latent_J=" << g.latent_j
               << ",free_volume_m3=" << g.free_volume_m3 << '}';
    };
    for (std::size_t i = 0; i < failed.size(); ++i) {
        const auto& g = failed[i];
        std::string reasons;
        const auto bad = [&](bool condition, const char* name) {
            if (condition) {
                if (!reasons.empty())
                    reasons += ',';
                reasons += name;
            }
        };
        bad(!std::isfinite(g.temperature_k) || g.temperature_k <= 0., "temperature");
        bad(!std::isfinite(g.pressure_pa) || g.pressure_pa < 0., "pressure");
        bad(!std::isfinite(g.mass_kg) || g.mass_kg <= 0., "mass");
        bad(!std::isfinite(g.energy_j), "energy");
        bad(!std::isfinite(g.chemical_j) || g.chemical_j < -1e-10, "chemical_energy");
        bad(!std::isfinite(g.oxidizer_kg) || g.oxidizer_kg < -1e-14, "oxygen");
        bad(g.oxidizer_kg > g.mass_kg + 1e-14, "oxygen_exceeds_mass");
        bad(!std::isfinite(g.vapor_kg) || g.vapor_kg < 0., "vapor");
        bad(g.vapor_kg > g.mass_kg + 1e-14, "vapor_exceeds_mass");
        bad(!std::isfinite(g.latent_j) || g.latent_j < 0., "latent_energy");
        if (reasons.empty())
            continue;
        ++count;
        if (count > 8)
            continue;
        report << "; gas[" << i << "]=" << scenario.gas_compartments[i].id << "; violated=" << reasons
               << "; previous=";
        values(previous[i]);
        report << "; rejected=";
        values(g);
        const auto& b = bindings[i];
        if (b.thermal_volume >= 0) {
            const auto& s = solids[b.thermal_volume];
            report << "; occupied_volume={geometric_m3=" << b.geometric_volume_m3
                   << ",initial_pore_m3=" << scenario.gas_compartments[i].volume_m3
                   << ",initial_reactant_kg=" << b.initial_reactant_kg << ",reactant_kg=" << s.reactant_kg
                   << ",activated_kg=" << s.activated_kg << ",residue_kg=" << s.residue_kg
                   << ",reactant_density=" << b.reactant_density << ",r2_condensed_kg=" << r2_condensed_mass(s)
                   << ",residue_density=" << b.residue_density << ",initial_liquid_kg=" << b.initial_liquid_kg
                   << ",liquid_kg=" << s.liquid_kg << ",liquid_density=" << b.liquid_density << '}';
        }
    }
    report << "; invalid_gas_count=" << count;
    return report.str();
}
