// Stochastic plate fracture work, paid once by each gas donor.
__global__ void leading_shell_apply_kernel(int count, DeviceRows rows, const DeviceChannel* channels,
                                           const int* offsets, const DeviceShellPatch* patches,
                                           ShellDamageState* damage, const DeviceVolume* volumes,
                                           const Material* materials, ThermalState* solid,
                                           const GasState* pressure_snapshot, GasState* gas, GasModel model,
                                           GasChannelState* states, const double* step, double damage_speed,
                                           double chemistry_speed, const double* plate_delta,
                                           const double* budget_scales, const double* pressure,
                                           const ShellDamageState* plate_clocks) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    auto& g = gas[i];
    double spent = 0.;
    for (int j = rows.offsets[i]; j < rows.offsets[i + 1]; ++j) {
        const int id = rows.ids[j];
        const auto& c = channels[id];
        if (c.from != i || !c.opening.stochastic_front || c.fracture_pixels)
            continue;
        const int k = offsets[c.shell] + c.shell_thermal_volume;
        auto& d = damage[k];
        if (c.opening.stochastic_front) {
            d.failure_hazard = plate_clocks[k].failure_hazard;
            d.rupture_events = plate_clocks[k].rupture_events;
        }
        const double da =
            plate_delta[k];
        const double work =
            c.opening.fracture_energy_j_per_m2 * patches[k].area_m2 * shell_remaining_barrier(d.thermal) * da;
        d.bulk = d.seam = fmin(1., d.bulk + da);
        states[id].fracture_work_j += work;
        spent += work;
        solid[k].damage = shell_material_damage(d, patches[k].seam_fraction);
        if (solid[k].damage >= 1.)
            solid[k].mode = CellMode::Spent;
        close_thermal_state(materials[volumes[k].object], volumes[k], solid[k], chemistry_speed);
    }
    g.energy_j -= spent;
    g.temperature_k = model.reference_temperature_k + g.energy_j / (g.mass_kg * model.cv_j_per_kg_k);
    g.pressure_pa = g.mass_kg * model.specific_r_j_per_kg_k * g.temperature_k / g.free_volume_m3;
}
