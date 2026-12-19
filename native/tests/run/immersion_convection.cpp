#include "battery_native/contracts/enclosure_medium.hpp"
#include "battery_native/lifecycle/lifecycle_solver.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond)
        throw std::runtime_error("immersion_convection_test failed: " + msg);
}

battery::Scenario make_prismatic_stack(int n_cells, double gap_m) {
    battery::Scenario sc;
    const double lx = 0.027;
    const double ly = 0.148;
    const double lz = 0.106;
    for (int i = 0; i < n_cells; ++i) {
        battery::CellConfig c;
        c.id = "cell_" + std::to_string(i);
        c.is_battery = true;
        c.shape = battery::ShapeKind::Prismatic;
        c.dimensions_m = {lx, ly, lz};
        c.position_m = {i * (lx + gap_m), 0.0, 0.0};
        c.heat_capacity_j_per_k = 950.0;
        c.electrical.enabled = true;
        c.electrical.resistance_ohm = 0.0020;
        c.electrical.nominal_capacity_coulomb = 58.0 * 3600.0;
        c.electrical.reversible_voltage_floor_v = 3.67;
        c.conversion.enabled = true;
        c.conversion.mass_kg = 0.926;
        c.conversion.cyclic_aging.enabled = true;
        c.conversion.cyclic_aging.sei_prefactor = 0.0012;
        c.conversion.cyclic_aging.sei_exponent = 0.55;
        c.conversion.cyclic_aging.activation_energy_j_per_mol = 20000.0;
        c.conversion.cyclic_aging.reference_temperature_k = 298.15;
        sc.cells.push_back(c);
    }
    return sc;
}

} // namespace

int main() {
    using namespace battery;

    // 1. Passive bath limit: Q = 0 must smoothly return h_natural_w_m2_k.
    auto pao = cavity_medium_preset("synthetic_pao");
    ImmersionChannelGeometry bench{0.002, 0.10, 0.15, 1.0};
    const double h_zero = compute_immersion_convection_h(pao, 0.0, bench, 1.0);
    require(std::abs(h_zero - pao.h_natural_w_m2_k) < 1e-9, "zero-flow must equal h_natural");

    // 2. Experimental open-slot benchmarks (2/6/10 mm x 0.5/1.0/2.0 L/min, PAO oil k=0.140).
    auto oil_exp = pao;
    oil_exp.density_kg_m3 = 804.0;
    oil_exp.specific_heat_j_kg_k = 2035.0;
    oil_exp.conductivity_w_m_k = 0.140;

    struct ExpCheck {
        double gap_m;
        double q_l_min;
        double h_meas;
        double tol_rel;
    };
    const ExpCheck checks[] = {
        {0.002, 0.52, 333.1, 0.12},
        {0.002, 1.03, 391.0, 0.12},
        {0.002, 2.06, 467.1, 0.12},
        {0.006, 0.52, 151.3, 0.12},
        {0.006, 1.03, 175.1, 0.12},
        {0.006, 2.06, 221.4, 0.12},
        {0.010, 1.03, 118.0, 0.14},
        {0.010, 2.06, 156.3, 0.14},
    };
    for (const auto& ck : checks) {
        ImmersionChannelGeometry g{ck.gap_m, 0.10, 0.15, 1.0};
        const double h_pred = compute_immersion_convection_h(oil_exp, ck.q_l_min, g, 1.0);
        const double rel_err = std::abs(h_pred - ck.h_meas) / ck.h_meas;
        if (rel_err > ck.tol_rel) {
            throw std::runtime_error("Benchmark mismatch at gap=" + std::to_string(ck.gap_m * 1e3) +
                                     "mm Q=" + std::to_string(ck.q_l_min) + " pred=" + std::to_string(h_pred) +
                                     " meas=" + std::to_string(ck.h_meas));
        }
    }

    // 3. Monotonicity with gap, flow, fluid aging viscosity, and user h_forced_ref override.
    const double h_2mm = compute_immersion_convection_h(pao, 1.0, {0.002, 0.10, 0.15, 1.0}, 1.0);
    const double h_6mm = compute_immersion_convection_h(pao, 1.0, {0.006, 0.10, 0.15, 1.0}, 1.0);
    const double h_10mm = compute_immersion_convection_h(pao, 1.0, {0.010, 0.10, 0.15, 1.0}, 1.0);
    require(h_2mm > h_6mm && h_6mm > h_10mm, "h must decrease strictly as channel gap widens");

    const double h_q_hi = compute_immersion_convection_h(pao, 2.0, {0.002, 0.10, 0.15, 1.0}, 1.0);
    require(h_q_hi > h_2mm, "h must increase strictly with volumetric flow rate");

    const double h_aged_oil = compute_immersion_convection_h(pao, 1.0, {0.002, 0.10, 0.15, 1.0}, 2.5);
    require(h_aged_oil < h_2mm, "higher oil viscosity must degrade heat transfer");

    auto pao_guided = pao;
    pao_guided.h_forced_ref_w_m2_k = pao.h_forced_ref_w_m2_k * 1.5;
    const double h_guided = compute_immersion_convection_h(pao_guided, 1.0, {0.006, 0.10, 0.15, 1.0}, 1.0);
    require(h_guided > h_6mm * 1.35, "user h_forced_ref override must scale forced slot convection");

    // 4. End-to-end LifecycleSolver test: 2 mm gap cools significantly better than 10 mm gap.
    const auto sc_narrow = make_prismatic_stack(4, 0.002);
    const auto sc_wide = make_prismatic_stack(4, 0.010);

    LifecycleSolverConfig cfg;
    cfg.max_cycles = 30;
    cfg.charge_current_a = 150.f; // ~2.6C high-heat charge
    cfg.discharge_current_a = 100.f;
    cfg.station_power_kw = 0.f;
    cfg.bms_derating_enabled = false;
    cfg.fluid = FluidPreset::SyntheticPAO;
    cfg.flow_rate_l_min = 4.0f; // 1 L/min per channel across 4 parallel Y-lanes
    cfg.flow_dir = {0.0, 1.0, 0.0};
    cfg.inlet_temp_c = 25.f;
    cfg.ambient_temp_c = 25.f;

    LifecycleSolver s_narrow, s_wide;
    s_narrow.reset(sc_narrow, cfg);
    s_wide.reset(sc_wide, cfg);
    require(std::abs(s_narrow.channel_geometry().gap_m - 0.002) < 1e-4, "auto-derived narrow gap must be 2 mm");
    require(std::abs(s_wide.channel_geometry().gap_m - 0.010) < 1e-4, "auto-derived wide gap must be 10 mm");
    require(std::abs(s_narrow.channel_geometry().parallel_channels - 4.0) < 1e-6, "expected 4 parallel channels");

    for (int i = 0; i < 30; ++i) {
        s_narrow.step_cycle(cfg);
        s_wide.step_cycle(cfg);
    }
    const float t_narrow = s_narrow.history().back().t_max_c;
    const float t_wide = s_wide.history().back().t_max_c;
    require(t_wide > t_narrow + 2.0f,
            "10 mm open gap must run noticeably hotter than 2 mm gap (narrow=" + std::to_string(t_narrow) +
                "C, wide=" + std::to_string(t_wide) + "C)");

    // 5. Shared geometry helper check on 4x4 cylindrical module (4 mm gap -> 4 parallel lanes).
    {
        std::vector<ImmersionCellFootprint> cyls;
        const double d = 0.018;
        const double pitch = d + 0.004;
        for (int ix = 0; ix < 4; ++ix)
            for (int iy = 0; iy < 4; ++iy)
                cyls.push_back({{ix * pitch, iy * pitch, 0.0}, {d, d, 0.065}, true});
        const auto g_cyl = derive_immersion_channel_geometry(cyls, {1.0, 0.0, 0.0});
        require(std::abs(g_cyl.gap_m - 0.004) < 1e-4, "4x4 cylinder median gap must be 4 mm");
        require(std::abs(g_cyl.parallel_channels - 4.0) < 1e-6, "4x4 cylinder module must have 4 parallel lanes");
    }

    // 6. Backward compatibility: explicit 0D conductance ignores gap geometry.
    auto cfg_0d = cfg;
    cfg_0d.explicit_cell_conductance_w_k = 12.0f;
    LifecycleSolver s_0d_a, s_0d_b;
    s_0d_a.reset(sc_narrow, cfg_0d);
    s_0d_b.reset(sc_wide, cfg_0d);
    for (int i = 0; i < 10; ++i) {
        s_0d_a.step_cycle(cfg_0d);
        s_0d_b.step_cycle(cfg_0d);
    }
    require(std::abs(s_0d_a.history().back().t_max_c - s_0d_b.history().back().t_max_c) < 1e-4f,
            "explicit 0D conductance mode must preserve gap-independent behavior");

    std::cout << "immersion_convection_test PASS (2mm=" << h_2mm << ", 6mm=" << h_6mm << ", 10mm=" << h_10mm
              << " W/m2K; T_narrow=" << t_narrow << "C vs T_wide=" << t_wide << "C)\n";
    return 0;
}
