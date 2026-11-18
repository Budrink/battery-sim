#include "battery_native/simulation/simulation.hpp"
#include "coupled_heat_reference.hpp"
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace battery;
namespace ref = coupled_reference;
void require(bool ok, const char* reason) {
    if (!ok)
        throw std::runtime_error(reason);
}

Scenario fixture(bool heat, bool flow, double dt, double alpha, unsigned seed) {
    Scenario s;
    s.name = "Numerical heat + pressure transport audit; no reactions or fitted data";
    s.settings = {ref::duration, dt, ref::duration, .4};
    s.settings.minimum_dt_s = dt >= .005 ? dt : 0.; // test-only refinement; production floor unchanged
    auto& m = s.gas_model;
    m.split_transport = m.cuda_kawasaki_transport = m.cuda_batched_transport = true;
    m.cuda_network_transport = m.averaged_network_transport = true;
    m.coupled_gas_films = m.joint_gas_surface_mixing = m.implicit_network_mixing = true;
    m.coupled_transport_interval_s = dt;
    m.averaged_payload_iterations = 128;
    m.implicit_temperature_tolerance_k = 1e-9;
    m.kawasaki_packet_fraction = alpha > 0 ? alpha : .03125;
    m.kawasaki_seed = seed;
    CellConfig c;
    c.id = "finite-wall";
    c.is_battery = false;
    c.dimensions_m = {.02, .01, .01};
    c.thermal_divisions = {2, 1, 1};
    c.heat_capacity_j_per_k = 2 * ref::solid_capacity;
    c.conductivity_w_per_m_k = {1., 1., 1.};
    c.initial_temperature_field_k = {450., 320.};
    s.cells.push_back(c);
    if (!heat) {
        // Two disconnected finite solids: no fake near-zero conductivity.
        s.cells.clear();
        for (int i = 0; i < 2; ++i) {
            auto isolated = c;
            isolated.id = "isolated-" + std::to_string(i);
            isolated.thermal_divisions = {1, 1, 1};
            isolated.heat_capacity_j_per_k = ref::solid_capacity;
            isolated.initial_temperature_field_k = {i ? 320. : 450.};
            s.cells.push_back(isolated);
        }
    }
    const auto y = ref::initial();
    for (int i = 0; i < 2; ++i) {
        GasCompartment g;
        g.id = "gas-" + std::to_string(i);
        g.volume_m3 = ref::volume;
        g.initial_mass_kg = y[i];
        g.initial_temperature_k = i ? 300. : 650.;
        s.gas_compartments.push_back(g);
        const std::string id = "face-" + std::to_string(i);
        const double sign = i ? 1. : -1.;
        s.ports.push_back({id,
                           heat ? c.id : s.cells[i].id,
                           0,
                           "contact",
                           i ? "+x" : "-x",
                           .0001,
                           {sign * .01, 0, 0},
                           {sign, 0, 0},
                           {.01, .01}});
        if (heat)
            s.gas_contacts.push_back({id, i, (i ? ref::film1 : ref::film0) / .0001});
    }
    GasChannel e;
    e.id = "passage";
    e.from = 0;
    e.to = 1;
    e.passage = true;
    e.area_m2 = flow ? ref::aperture : 0.;
    e.discharge_coefficient = .7;
    s.gas_channels.push_back(e);
    return s;
}
struct Sample {
    ref::State state;
    double residual = 0.;
};
Sample run(bool heat, bool flow, bool mc, double dt, double alpha, unsigned seed) {
    Simulation sim(fixture(heat, flow, dt, alpha, seed));
    sim.set_colored_kawasaki(mc);
    require(!sim.thermal_monte_carlo(), "Audit must use deterministic heat operator");
    double worst = 0.;
    while (!sim.finished()) {
        require(sim.step(), "Incomplete coupled audit");
        const auto d = sim.process_diagnostics();
        worst = std::max(worst, std::abs(d.thermal_residual_j));
        require(std::abs(d.mass_residual_kg) < 1e-14 && worst < 1e-9,
                "Heat/mass composition violated mass or energy conservation");
    }
    const auto d = sim.process_diagnostics();
    ref::State y{};
    for (int i = 0; i < 2; ++i) {
        y[i] = d.gas[i].mass_kg;
        y[i + 2] = y[i] * ref::cv * d.gas[i].temperature_k;
        y[i + 4] = ref::solid_capacity * sim.thermal_states()[i].temperature_k;
    }
    const auto initial = ref::initial();
    double delta = 0.;
    for (int i = 2; i < 6; ++i)
        delta += y[i] - initial[i];
    require(std::abs(delta) < 1e-9, "Independent absolute-energy balance failed");
    return {y, worst};
}
struct Moment {
    double sum = 0., square = 0.;
    int n = 0;
    void add(double x) {
        sum += x;
        square += x * x;
        ++n;
    }
    double mean() const {
        return sum / n;
    }
    double sem() const {
        return n > 1 ? std::sqrt(std::max(0., square - sum * sum / n) / (n * (n - 1))) : 0.;
    }
};
double compare(const char* name, bool heat, bool flow, bool mc, double dt, double alpha,
               const ref::State& expected, int seeds, bool strict) {
    std::array<Moment, 4> temp;
    Moment mass;
    double residual = 0.;
    for (int seed = 0; seed < seeds; ++seed) {
        const auto result = run(heat, flow, mc, dt, alpha, 517 + seed);
        const auto t = ref::temperatures(result.state);
        for (int i = 0; i < 4; ++i)
            temp[i].add(t[i]);
        mass.add(ref::initial()[0] - result.state[0]);
        residual = std::max(residual, result.residual);
    }
    const auto exact = ref::temperatures(expected);
    double worst = 0.;
    bool passed = true;
    for (int i = 0; i < 4; ++i) {
        const double error = std::abs(temp[i].mean() - exact[i]);
        worst = std::max(worst, error);
        passed &= error < .3 + 4 * temp[i].sem();
        std::cout << "COUPLED," << name << ',' << (mc ? "MC" : "network") << ',' << dt << ',' << alpha << ','
                  << seeds << ',' << i << ',' << exact[i] << ',' << temp[i].mean() << ',' << temp[i].sem()
                  << ',' << error << '\n';
    }
    const double transferred = ref::initial()[0] - expected[0];
    if (flow)
        passed &= std::abs(mass.mean() - transferred) < .01 * transferred + 4 * mass.sem();
    std::cout << "BALANCE," << name << ',' << (mc ? "MC" : "network") << ',' << dt
              << ",residual_J=" << residual << ",transport_expected=" << transferred
              << ",mean=" << mass.mean() << ",sem=" << mass.sem() << std::endl;
    if (strict)
        require(passed, "Refined combined heat/flow solution disagrees with independent reference");
    return worst;
}
void production_wall_simulation() {
    for (bool mc : {false, true}) {
        double previous = 0.;
        for (double dt : {.0001, .00005, .000025}) {
            auto scene = fixture(true, true, dt, 1e-5, 41);
            scene.settings.duration_s = .001;
            scene.gas_model.directional_inertia = true;
            scene.gas_model.dynamic_viscosity_pa_s = 2e-5;
            scene.gas_model.kinetic_angular_connectivity = true;
            scene.gas_model.diagnostic_wall_loss_mean = .5;
            scene.gas_channels[0].flow_direction = {-1, 0, 0};
            scene.gas_channels[0].inertial_length_m = .01;
            Simulation sim(scene);
            sim.set_colored_kawasaki(mc);
            while (sim.time_s() < .0005 - 1e-12) {
                require(sim.step(.0005 - sim.time_s()), "Incomplete kinetic Simulation");
                require(std::abs(sim.process_diagnostics().thermal_residual_j) < 1e-8,
                        "Simulation wall ledger mismatch");
            }
            const auto checkpoint = sim.save_checkpoint("kinetic-wall-fixture-v1");
            Simulation resumed(scene);
            resumed.restore_checkpoint(checkpoint, "kinetic-wall-fixture-v1");
            sim.run_to_end();
            resumed.run_to_end();
            require(sim.save_checkpoint("kinetic-wall-fixture-v1") ==
                        resumed.save_checkpoint("kinetic-wall-fixture-v1"),
                    "Full Simulation restart changed kinetic trajectory");
            const auto d = sim.process_diagnostics();
            require(std::abs(d.thermal_residual_j) < 1e-8 && std::abs(d.mass_residual_kg) < 1e-14,
                    "Full Simulation wall/thermal/mass composition lost balance");
            const double t = sim.thermal_states()[1].temperature_k;
            std::cout << "SIM_WALL," << mc << ",dt=" << dt << ",wall_K=" << t << ",delta_K=" << t - previous
                      << ",energy_residual_J=" << d.thermal_residual_j << std::endl;
            if (previous > 0.)
                require(std::abs(t - previous) < .1, "Wall operator coarse/fine trajectory diverged");
            previous = t;
        }
    }
}
int main(int argc, char** argv) {
    try {
        if (argc > 1 && std::string(argv[1]) == "--kinetic-walls") {
            production_wall_simulation();
            return 0;
        }
        std::cout << std::setprecision(12);
        const auto coarse = ref::simultaneous(ref::duration, 10000),
                   fine = ref::simultaneous(ref::duration, 20000);
        for (int i = 0; i < 6; ++i)
            require(std::abs(coarse[i] - fine[i]) < 1e-10 * std::abs(fine[i]) + 1e-16,
                    "Simultaneous ODE reference not converged");
        std::cout << "COUPLED_HEADER,case,backend,dt,alpha,seeds,node,reference_K,mean_K,sem_K,error_K\n";
        for (int test = 0; test < 3; ++test) {
            const bool heat = test != 1, flow = test != 0;
            const char* name = test == 0 ? "heat_exact" : test == 1 ? "flow_exact" : "simultaneous_ODE";
            const auto expected = test == 0   ? ref::heat_exact(ref::duration)
                                  : test == 1 ? ref::flow_exact(ref::duration)
                                              : fine;
            double first = 0., last = 0.;
            for (double dt : {.005, .00125, .0003125, .000078125}) {
                last = compare(name, heat, flow, false, dt, 0., expected, 1, dt == .000078125);
                if (dt == .005)
                    first = last;
            }
            require(last < first * .6 + 1e-8,
                    "Deterministic splitting does not converge with time refinement");
            if (test == 0)
                continue;
            compare(name, heat, flow, true, .005, .03125, expected, 32, false);
            compare(name, heat, flow, true, .005, .001953125, expected, 32, false);
            for (double dt : {.005, .00125, .0003125, .000078125})
                compare(name, heat, flow, true, dt, .0001220703125, expected, 32, dt == .000078125);
        }
        std::cout << "Heat + pressure transport composition: passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
