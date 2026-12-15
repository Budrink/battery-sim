// Shell integrity only. Gas thermodynamics and fluxes stay in gas_kernels.cuh.
// Bulk and weak perimeter have independent irreversible damage at one local T.
struct DeviceShellPatch {
    int channel = -1;
    double seam_fraction = 0., failure_hazard = 1., area_m2 = 0.;
    std::uint64_t random_key = 0;
    OpeningRectangle rectangle;
    double weak_fraction = 0., weak_factor = 1.;
    int neighbors[4]{-1, -1, -1, -1}; // same physical plate, shared edges only
};
__global__ void shell_damage_apply_kernel(int count, const DeviceVolume* volumes, const Material* materials,
                                          const ThermalState* old, ThermalState* next, DeviceRows rows,
                                          const DeviceChannel* channels, const GasChannelState* channel_next,
                                          const DeviceShellPatch* patches, const ShellDamageState* damage,
                                          ShellDamageState* updated, const ShellDamageState* rates,
                                          const double* step, double speed) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const int object = volumes[i].object;
    const double before = next[i].damage;
    if (patches) {
        updated[i] = damage[i];
        const auto& p = patches[i];
        if (p.channel >= 0) {
            // Recover thermal loss of remaining integrity from the solid step.
            // Keep it separate: only pressure advances mechanical opening.
            const double remaining = 1. - old[i].damage;
            const double fraction =
                remaining > 0 ? fmin(1., fmax(0., next[i].damage - old[i].damage) / remaining) : 0.;
            auto d = damage[i];
            d.thermal += (1. - d.thermal) * fraction;
            updated[i] = d;
            next[i].damage = shell_material_damage(d, p.seam_fraction);
        }
    }
    if (next[i].damage >= 1.)
        next[i].mode = CellMode::Spent;
    // Damage changes constitutive T(U,D), never adds heat to U.
    if (next[i].damage != before)
        close_thermal_state(materials[object], volumes[i], next[i], speed);
}
__global__ void shell_aperture_kernel(int count, const DeviceChannel* channels, const int* offsets,
                                      const DeviceShellPatch* patches, const ShellDamageState* damage,
                                      GasChannelState* state, DeviceScalar time_input, const double* step,
                                      bool leading = false) {
    const double time = time_input;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count || !channels[i].opening.enabled || channels[i].fracture_pixels)
        return;
    const auto& c = channels[i];
    double fraction = 0., bulk = 0., seam = 0., thermal = 0.;
    const int begin = shell_begin(c, offsets), end = shell_end(c, offsets);
    // Nonlinear law BEFORE area averaging; corner tiles can have larger areas.
    for (int j = begin; j < end; ++j) {
        const double f = patches[j].seam_fraction;
        const auto d = damage[j];
        fraction += patches[j].area_m2 * ((1 - f) * shell_open_fraction(c.opening, d.bulk) +
                                          f * shell_open_fraction(c.opening, d.seam));
        bulk = fmax(bulk, d.bulk);
        if (f > 0)
            seam = fmax(seam, d.seam);
        thermal = fmax(thermal, d.thermal);
    }
    auto& s = state[i];
    s.opening_fraction = fmin(1., fraction / c.area);
    s.max_bulk_damage = bulk;
    s.max_seam_damage = seam;
    s.max_thermal_damage = thermal;
    s.effective_area_m2 = c.area * s.opening_fraction;
    if (!s.open && s.opening_fraction > 0) {
        s.open = true;
        s.opened_s = leading ? time : time + *step;
    }
}
__global__ void shell_validate_kernel(int count, const ShellDamageState* damage, int nc,
                                      const GasChannelState* channels, StepResult* status) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count &&
        (!isfinite(damage[i].bulk) || !isfinite(damage[i].seam) || !isfinite(damage[i].thermal) ||
         !isfinite(damage[i].failure_hazard) || damage[i].failure_hazard < 0 || damage[i].bulk < 0 ||
         damage[i].bulk > 1 || damage[i].seam < 0 || damage[i].seam > 1 || damage[i].thermal < 0 ||
         damage[i].thermal > 1))
        atomicOr(&status->invalid, 8u);
    if (i < nc) {
        const auto& c = channels[i];
        if (!isfinite(c.opening_fraction) || c.opening_fraction < 0 || c.opening_fraction > 1 ||
            !isfinite(c.effective_area_m2) || c.effective_area_m2 < 0 || !isfinite(c.mass_flow_kg_s))
            atomicOr(&status->invalid, 16u);
    }
}
