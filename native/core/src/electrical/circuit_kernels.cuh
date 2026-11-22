// Included in the solver's device namespace after Material/ElectricalState.
// One deterministic MNA solve for a small module; no inter-block partial reads.
__device__ bool solve_circuit_stage(int nodes, const CircuitBranch* branches, int count,
                                    double* resistance, double* emf_offset, double* matrix, double* rhs,
                                    double* current, double* voltage, const Material* materials,
                                    const ElectricalState* committed, const ElectricalState* state,
                                    const CellState* macro_cells, double interval_s, PhysicsModules modules) {
    bool valid = true;
    for (int k = 0; k < count; ++k) {
        const auto& b = branches[k];
        if (b.kind != CircuitKind::Battery) {
            resistance[k] = 0.;
            emf_offset[k] = 0.;
            continue;
        }
        if (state[b.object].error)
            valid = false;
        const auto& law = materials[b.object].electrical;
        const double r_tot = state[b.object].resistance_ohm;
        const double z0 = committed[b.object].polarization_current_a;
        const auto eq = rc_circuit_branch_equivalence(law, r_tot, z0, interval_s, modules);
        const double thermal_emf =
            macro_cells ? peltier_thermal_emf_offset_v(law, committed[b.object].coulomb_soc,
                                                       macro_cells[b.object].temperature_k, modules)
                        : 0.;
        resistance[k] = eq.resistance_ohm;
        emf_offset[k] = eq.emf_offset_v + thermal_emf;
    }
    return valid &&
           solve_circuit(nodes, branches, count, resistance, matrix, rhs, current, voltage, emf_offset);
}
__global__ void circuit_kernel(int nodes, const CircuitBranch* branches, int count, double* resistance,
                               double* emf_offset, double* matrix, double* rhs, double* current,
                               double* voltage, CurrentPoint* terminal_voltage, Material* materials,
                               const ElectricalState* committed, ElectricalState* state,
                               const CellState* macro_cells, double horizon, PhysicsModules modules) {
    if (blockIdx.x || threadIdx.x)
        return;
    bool any_rc = false;
    for (int k = 0; k < count; ++k)
        if (branches[k].kind == CircuitKind::Battery &&
            has_rc_relaxation(materials[branches[k].object].electrical, modules))
            any_rc = true;
    if (any_rc && horizon > 0.) {
        const bool ok_h = solve_circuit_stage(nodes, branches, count, resistance, emf_offset, matrix, rhs,
                                              current, voltage, materials, committed, state, macro_cells,
                                              horizon, modules);
        for (int k = 0; k < count; ++k) {
            const auto& b = branches[k];
            if (b.kind == CircuitKind::Battery)
                materials[b.object].electrical.current_a = ok_h ? fmax(0., current[k]) : 0.;
        }
    }
    const bool valid = solve_circuit_stage(nodes, branches, count, resistance, emf_offset, matrix, rhs,
                                           current, voltage, materials, committed, state, macro_cells, 0.,
                                           modules);
    for (int k = 0; k < count; ++k) {
        const auto& b = branches[k];
        if (b.kind != CircuitKind::Battery)
            continue;
        auto& e = state[b.object];
        auto& m = materials[b.object];
        if (!valid || current[k] < -1e-10 || voltage[k] < -1e-10) {
            e.error = 4; // reject candidate: singular circuit, KCL/work error or unsupported discharge
            m.electrical.current_a = 0;
            continue;
        }
        const double i = fmax(0., current[k]);
        terminal_voltage[b.object] = {0., fmax(0., voltage[k])};
        m.electrical.current_a = any_rc && horizon > 0. ? fmax(i, m.electrical.current_a) : i;
        m.current = {nullptr, 0};
        m.voltage = {terminal_voltage + b.object, 1};
        const bool rc = has_rc_relaxation(m.electrical, modules);
        const double alpha = rc ? m.electrical.polarization_resistance_fraction : 0.;
        const double r0 = (1. - alpha) * e.resistance_ohm, r1 = alpha * e.resistance_ohm;
        const double z0 = rc ? committed[b.object].polarization_current_a : 0.;
        e.current_a = e.outlet_current_a = i;
        e.polarization_current_a = z0;
        e.polarization_voltage_v = r1 * z0;
        e.polarization_energy_j = rc ? .5 * m.electrical.polarization_tau_s * r1 * z0 * z0 : 0.;
        e.ohmic_drop_v = i * r0 + e.polarization_voltage_v;
        e.power_w = i * i * r0 + z0 * z0 * r1;
    }
}
__global__ void circuit_step_kernel(int nodes, const CircuitBranch* branches, int count, double* resistance,
                                    double* emf_offset, double* matrix, double* rhs, double* current,
                                    double* voltage, CurrentPoint* terminal_voltage, Material* materials,
                                    const ElectricalState* committed, ElectricalState* state,
                                    const CellState* macro_cells, const double* step,
                                    PhysicsModules modules) {
    if (blockIdx.x || threadIdx.x)
        return;
    const bool valid = solve_circuit_stage(nodes, branches, count, resistance, emf_offset, matrix, rhs,
                                           current, voltage, materials, committed, state, macro_cells,
                                           *step, modules);
    for (int k = 0; k < count; ++k) {
        const auto& b = branches[k];
        if (b.kind != CircuitKind::Battery)
            continue;
        auto& e = state[b.object];
        auto& m = materials[b.object];
        if (!valid || current[k] < -1e-10 || voltage[k] < -1e-10) {
            e.error = 4;
            m.electrical.current_a = 0;
            continue;
        }
        const double i = fmax(0., current[k]);
        terminal_voltage[b.object] = {0., fmax(0., voltage[k])};
        m.electrical.current_a = i;
        m.current = {nullptr, 0};
        m.voltage = {terminal_voltage + b.object, 1};
        e.current_a = e.outlet_current_a = i;
    }
}
