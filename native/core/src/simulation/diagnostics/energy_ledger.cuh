// Mass, thermal, chemical and electrical balance diagnostics.
// Included by the owning .cu translation unit; not a standalone header.

ProcessDiagnostics CudaSolver::process_diagnostics() const {
    const auto& p = *impl_;
    ProcessDiagnostics out;
    p.gas.compartments_a.download(out.gas);
    p.gas.channel_state.download(out.channels);
    if (p.mechanics.fracture_pixels) {
        std::vector<ShellDamageState> pixels(p.mechanics.fracture_pixels->n);
        check(cudaMemcpy(pixels.data(), p.mechanics.shell_damage->p + p.solid.volumes.n,
                         pixels.size() * sizeof(ShellDamageState), cudaMemcpyDeviceToHost),
              "pixel observations");
        out.fracture_pixels.reserve(pixels.size());
        for (std::size_t i = 0; i < pixels.size(); ++i) {
            const auto& geometry = p.mechanics.fracture_mesh.pixels[i];
            out.fracture_pixels.push_back({geometry.object, geometry.local, pixels[i].bulk});
        }
    }
    for (std::size_t i = 0; i < out.channels.size(); ++i) {
        const auto& c = p.scenario.gas_channels[i];
        if (!c.opening.stochastic_front)
            continue;
        const auto& patch =
            p.mechanics.shell_geometry[p.mesh.object_offsets[c.shell_object] + c.shell_thermal_volume];
        auto& d = out.channels[i];
        if (patch.seam_fraction > 0)
            opened_strips(patch.rectangle, d.opening_fraction, d.aperture_strips_m.data());
        else
            d.aperture_radius_m = clipped_disk_radius(patch.rectangle.width, patch.rectangle.height,
                                                      c.opening.valve_u_m, c.opening.valve_v_m,
                                                      d.opening_fraction);
    }
    std::vector<ThermalState> field;
    p.solid.state_a.download(field);
    double initial_thermal = 0, current_thermal = 0, released = 0, boundary = 0, vent = 0, chemical = 0,
           initial_chemical = 0, initial_mass = 0, current_mass = 0, legacy_ejected = 0;
    double initial_oxidizer = 0, accounted_oxidizer = 0;
    for (std::size_t i = 0; i < field.size(); ++i) {
        const auto& v = p.mesh.volumes[i];
        const auto& c = p.scenario.cells[v.object];
        const auto& st = field[i];
        const double fraction = v.capacity_j_per_k / c.heat_capacity_j_per_k;
        double initial_node_energy = thermal_energy(c.heat_capacity_law, v.capacity_j_per_k,
                                                    v.initial_temperature_k,
                                                    p.mechanics.reference_shell_damage[i]);
        if (c.conversion.enabled)
            initial_node_energy +=
                c.conversion.mass_kg * fraction *
                (c.conversion.initial_precursor_fraction +
                 (c.conversion.full_charge_energy_j >= 0. ? 0. : c.conversion.initial_charged_fraction)) *
                (c.conversion.activated_cp - c.conversion.reactant_cp) *
                (v.initial_temperature_k - p.scenario.gas_model.reference_temperature_k);
        initial_thermal += initial_node_energy;
        current_thermal += st.stored_energy_j;
        released += st.released_energy_j;
        boundary += st.boundary_energy_out_j;
        vent += st.vent_heat_out_j;
        out.joule_energy_j += st.joule_energy_j;
        out.reversible_energy_j += st.reversible_energy_j;
        out.electrical_chemical_input_j += st.electrical_chemical_input_j;
        chemical += st.chemical_energy_remaining_j + st.sterilized_chemical_j;
        legacy_ejected += st.ejected_chemical_energy_j;
        initial_chemical += fraction * (c.conversion.enabled ? c.conversion.mass_kg * c.conversion.net_heat_j_per_kg
                                                             : c.runaway_energy_j);
        if (c.conversion.enabled)
            initial_chemical += fraction * c.conversion.mass_kg * c.conversion.initial_charged_fraction *
                                charge_energy_per_kg(c.conversion);
        if (c.conversion.enabled)
            initial_chemical += fraction * c.conversion.volatile_phase.initial_mass_kg *
                                c.conversion.volatile_phase.chemical_j_per_kg;
        if (c.conversion.enabled && c.conversion.residue_oxidation.rate_per_s > 0.)
            initial_chemical += fraction * c.conversion.mass_kg *
                                c.conversion.residue_oxidation.heat_j_per_kg;
        if (c.conversion.enabled) {
            initial_mass += (c.conversion.mass_kg + c.conversion.volatile_phase.initial_mass_kg) * fraction;
            current_mass += st.reactant_kg + st.activated_kg + st.residue_kg + st.liquid_kg;
            if (st.reactant_kg < 0 || st.activated_kg < 0 || st.residue_kg < 0)
                throw std::runtime_error("Negative reacting inventory");
        }
    }
    for (std::size_t i = 0; i < out.gas.size(); ++i) {
        const auto& g = out.gas[i];
        const auto& c = p.scenario.gas_compartments[i];
        if (!std::isfinite(g.temperature_k) || g.temperature_k <= 0 || !std::isfinite(g.pressure_pa) ||
            g.mass_kg <= 0 || g.chemical_j < -1e-10 || !std::isfinite(g.chemical_j) ||
            !std::isfinite(g.oxidizer_kg) || g.oxidizer_kg < -1e-14 || g.oxidizer_kg > g.mass_kg + 1e-14)
            throw std::runtime_error("Nonphysical gas state");
        initial_mass += c.initial_mass_kg;
        current_mass += g.mass_kg;
        chemical += g.chemical_j;
        current_thermal += g.energy_j + g.latent_j;
        initial_chemical += c.initial_chemical_j;
        released += g.released_energy_j;
        initial_oxidizer += c.initial_mass_kg * c.initial_oxidizer_mass_fraction;
        accounted_oxidizer += g.oxidizer_kg + g.consumed_oxidizer_kg;
        initial_thermal += c.initial_mass_kg * p.scenario.gas_model.cv_j_per_kg_k *
                           (c.initial_temperature_k - p.scenario.gas_model.reference_temperature_k);
        out.escaped_mass_kg += g.ambient_mass_out_kg;
        out.escaped_energy_j += g.ambient_energy_out_j;
        out.escaped_chemical_j += g.ambient_chemical_out_j;
        out.escaped_oxidizer_kg += g.ambient_oxidizer_out_kg;
    }
    for (std::size_t i = 0; i < out.channels.size(); ++i)
        if (p.scenario.gas_channels[i].to < 0) {
            const auto& ch = out.channels[i];
            out.escaped_mass_kg += ch.transferred_kg;
            out.escaped_energy_j += ch.transferred_energy_j;
            out.escaped_chemical_j += ch.transferred_chemical_j;
            out.escaped_oxidizer_kg += ch.transferred_oxidizer_kg;
        }
    out.mass_residual_kg = current_mass + out.escaped_mass_kg - initial_mass;
    out.oxidizer_residual_kg = accounted_oxidizer + out.escaped_oxidizer_kg - initial_oxidizer;
    for (const auto& channel : out.channels)
        out.fracture_work_j += channel.fracture_work_j;
    if (p.gas.cuda_gas && p.scenario.gas_model.directional_inertia)
        for (const auto& m : p.gas.cuda_gas->directional_memory())
            out.gas_kinetic_j += m.kinetic_j;
    out.thermal_residual_j = current_thermal + out.gas_kinetic_j + out.fracture_work_j - initial_thermal -
                             (released + out.joule_energy_j + out.reversible_energy_j - boundary - vent -
                              out.escaped_energy_j);
    out.chemical_residual_j = chemical + released + legacy_ejected + out.escaped_chemical_j -
                              initial_chemical - out.electrical_chemical_input_j;
    return out;
}
