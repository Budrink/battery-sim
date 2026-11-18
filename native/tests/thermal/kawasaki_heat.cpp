#include "battery_native/simulation/simulation.hpp"
#include "battery_native/thermal/kawasaki_heat.hpp"
#include "battery_native/scenario_io.hpp"
#include "battery_native/io/checkpoint_io.hpp"
#include "battery_native/geometry/control_volume_geometry.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace battery;
void require(bool ok, const char* why) {
    if (!ok)
        throw std::runtime_error(why);
}
Scenario pairs(int count = 256, double dt = .01) {
    Scenario s;
    s.name = "MC heat pair ensemble";
    s.settings = {.duration_s=.2, .max_dt_s=dt, .output_interval_s=.2, .stability_factor=.2};
    for (int i = 0; i < count; ++i) {
        CellConfig c;
        c.id = "pair-" + std::to_string(i);
        c.dimensions_m = {2, 1, 1};
        c.position_m = {double(3 * i), 0, 0};
        c.thermal_divisions = {2, 1, 1};
        c.heat_capacity_j_per_k = 2;
        c.conductivity_w_per_m_k = {1, 1, 1};
        c.initial_temperature_field_k = {400, 300};
        s.cells.push_back(c);
    }
    return s;
}
void same(const std::vector<ThermalState>& a, const std::vector<ThermalState>& b) {
    require(a.size() == b.size(), "Field count changed");
    for (std::size_t i = 0; i < a.size(); ++i)
        require(a[i].temperature_k == b[i].temperature_k && a[i].stored_energy_j == b[i].stored_energy_j &&
                    a[i].damage == b[i].damage,
                "Random stream or committed field changed");
}
double ensemble(double dt) {
    Simulation sim(pairs(512, dt));
    sim.set_thermal_monte_carlo(true);
    sim.run_to_end();
    double average = 0.;
    const auto& field = sim.thermal_states();
    for (std::size_t i = 0; i < field.size(); i += 2) {
        require(field[i].temperature_k >= field[i + 1].temperature_k && field[i].temperature_k <= 400 &&
                    field[i + 1].temperature_k >= 300,
                "Pair overshot equilibrium");
        require(std::abs(field[i].stored_energy_j + field[i + 1].stored_energy_j - 700) < 1e-9,
                "Pair energy not conserved");
        average += field[i].temperature_k;
    }
    average /= 512;
    const double exact = 350 + 50 * std::exp(-.4);
    std::cout << "dt=" << dt << " ensemble T=" << average << " exact=" << exact << '\n';
    require(std::abs(average - exact) < .7, "MC mean does not match physical pair time");
    require(std::abs(sim.energy_balance_residual_j()) < 1e-7, "Global energy ledger failed");
    return average;
}
void chain(double dt) {
    auto s = pairs(512, dt);
    for (auto& c : s.cells) {
        c.dimensions_m = {3, 1, 1};
        c.thermal_divisions = {3, 1, 1};
        c.heat_capacity_j_per_k = 3;
        c.initial_temperature_field_k = {400, 300, 300};
    }
    Simulation sim(s);
    sim.set_thermal_monte_carlo(true);
    sim.run_to_end();
    double average[3]{};
    const auto& field = sim.thermal_states();
    for (std::size_t i = 0; i < field.size(); i += 3) {
        double energy = 0;
        for (int j = 0; j < 3; ++j) {
            average[j] += field[i + j].temperature_k / 512.;
            energy += field[i + j].stored_energy_j;
            require(field[i + j].temperature_k >= 300 && field[i + j].temperature_k <= 400,
                    "Matching sweep violates maximum principle");
        }
        require(std::abs(energy - 1000) < 1e-8, "Matching sweep loses energy");
    }
    const double base = 1000. / 3., slow = 50 * std::exp(-.2), fast = 100. / 6. * std::exp(-.6);
    const double exact[]{base + slow + fast, base - 2 * fast, base - slow + fast};
    for (int j = 0; j < 3; ++j)
        require(std::abs(average[j] - exact[j]) < .7, "Graph matching changes physical diffusion time");
    std::cout << "Three-node chain dt=" << dt << " T=" << average[0] << "," << average[1] << "," << average[2]
              << '\n';
}
void stiff_local_transport(bool stochastic) {
    auto s = pairs(512, .1);
    for (auto& c : s.cells) {
        c.dimensions_m = {3, 1, 1};
        c.thermal_divisions = {3, 1, 1};
        c.heat_capacity_j_per_k = 3.;
        c.conductivity_w_per_m_k = {10., 10., 10.};
        c.initial_temperature_field_k = {400., 300., 300.};
        c.control_volumes = std::make_shared<geometry::ControlVolumes>(
            geometry::box({3.,1.,1.}, {3,1,1}));
    }
    Simulation sim(s);
    sim.set_thermal_monte_carlo(stochastic);
    require(sim.step() && std::abs(sim.time_s() - .1) < 1e-12,
            "Stiff solid still throttles the outer physical clock");
    sim.run_to_end();
    double mean[3]{};
    const auto& field = sim.thermal_states();
    for (std::size_t i = 0; i < field.size(); i += 3) {
        double energy = 0.;
        for (int j = 0; j < 3; ++j) {
            mean[j] += field[i+j].temperature_k / 512.;
            energy += field[i+j].stored_energy_j;
            require(field[i+j].temperature_k >= 300. && field[i+j].temperature_k <= 400.,
                    "Local thermal subcycle overshot equilibrium");
        }
        require(std::abs(energy - 1000.) < 1e-8, "Local thermal subcycle loses energy");
    }
    const double base=1000./3., slow=50*std::exp(-2.), fast=100./6.*std::exp(-6.);
    const double exact[]{base+slow+fast,base-2*fast,base-slow+fast};
    for (int j=0;j<3;++j)
        require(std::abs(mean[j]-exact[j]) < .5, "Stiff local transport fails analytic diffusion");
    std::cout << "Local stiff chain MC=" << stochastic << " mean=" << mean[0] << ',' << mean[1]
              << ',' << mean[2] << " outer steps=" << sim.step_count() << '\n';
}
int main(int argc, char** argv) {
    try {
        require(argc == 2, "Expected coupled example path");
        for (double mean : {.0001, .1, 5., 9.999}) {
            double sum = 0.;
            for (int i = 0; i < 200000; ++i) {
                double q =
                    mc_heat::sample(mean, 10., mc_heat::uniform(42, i, 0, 0), mc_heat::uniform(42, i, 0, 1));
                require(q >= 0 && q <= 10., "Unbounded packet");
                sum += q;
            }
            require(std::abs(sum / 200000 - mean) < .002, "Biased packet sampling");
        }
        const double coarse = ensemble(.01), fine = ensemble(.005);
        require(std::abs(coarse - fine) < .7, "Physical MC time depends on step count");
        chain(.01);
        chain(.005);
        stiff_local_transport(false);
        stiff_local_transport(true);
        auto s = pairs(16);
        auto mesh = build_thermal_mesh(s);
        RuntimeParameters runtime;
        CudaSolver a(s, mesh, 64), b(s, mesh, 256);
        a.set_thermal_monte_carlo(true, 91);
        b.set_thermal_monte_carlo(true, 91);
        double time = 0.;
        std::vector<ThermalState> fa, fb;
        for (int i = 0; i < 5; ++i) {
            double dt = a.step(time, .01, .2, runtime);
            require(b.step(time, .01, .2, runtime) == dt, "Tiling changed dt");
            time += dt;
        }
        a.download_field(fa);
        b.download_field(fb);
        same(fa, fb);
        const auto checkpoint = a.save_state();
        // Previous format: neither thermal RNG nor pressure-history suffix.
        std::string v2 = checkpoint;
        v2.replace(v2.find("cuda-state-v6"), 13, "cuda-state-v2");
        v2.resize(v2.size() - sizeof(bool) - 5 * sizeof(std::uint64_t)
                  - s.gas_compartments.size() * sizeof(double));
        const auto hash = battery::checkpoint::checksum(v2.data(), v2.size());
        v2.append(reinterpret_cast<const char*>(&hash), sizeof(hash));
        CudaSolver legacy(s, mesh);
        legacy.restore_state(v2);
        require(!legacy.thermal_monte_carlo(), "Legacy restart must default to deterministic heat");
        legacy.download_field(fb);
        same(fa, fb);
        a.prepare_step(time, .01, .2, runtime);
        a.discard_step();
        require(a.save_state() == checkpoint, "Rejected step consumed RNG or changed state");
        CudaSolver restored(s, mesh);
        restored.restore_state(checkpoint);
        require(restored.thermal_monte_carlo(), "Checkpoint lost MC selection");
        a.step(time, .01, .2, runtime);
        restored.step(time, .01, .2, runtime);
        a.download_field(fa);
        restored.download_field(fb);
        same(fa, fb);
        a.set_thermal_monte_carlo(false);
        a.download_field(fb);
        same(fa, fb);
        a.set_thermal_monte_carlo(true, 91);
        a.download_field(fb);
        same(fa, fb);
        auto nonlinear = pairs(1);
        auto& law = nonlinear.cells[0].heat_capacity_law;
        law.reference_temperature_k = 300;
        law.factor.count = 2;
        law.factor.temperature_k[0] = 300;
        law.factor.temperature_k[1] = 400;
        law.factor.value[0] = 1;
        law.factor.value[1] = 2;
        Simulation nl(nonlinear);
        nl.set_thermal_monte_carlo(true);
        nl.run_to_end();
        require(std::abs(nl.energy_balance_residual_j()) < 1e-8, "Variable capacity conservation failed");
        require(nl.thermal_states()[0].temperature_k >= nl.thermal_states()[1].temperature_k,
                "Variable capacity overshoot");
        auto cooling = pairs(1);
        cooling.cells[0].initial_temperature_field_k.clear();
        cooling.cells[0].initial_temperature_k = 400;
        cooling.cells[0].isothermal = true;
        cooling.cells[0].thermal_divisions = {4, 2, 2};
        cooling.ports = {{"face", "pair-0", 0, "cooling", "+x", 1, {1, 0, 0}, {1, 0, 0}}};
        cooling.boundaries = {{"ambient", "face", 0, 300, 2}};
        Simulation cool(cooling);
        cool.set_thermal_monte_carlo(true);
        cool.run_to_end();
        require(cool.boundary_energy_out_j() > 0 && std::abs(cool.energy_balance_residual_j()) < 1e-8,
                "MC boundary ledger failed");
        for (const auto& state : cool.thermal_states())
            require(std::abs(state.temperature_k - cool.thermal_states()[0].temperature_k) < 1e-10,
                    "MC broke isothermal object");
        auto uniform = pairs(1);
        uniform.cells[0].initial_temperature_field_k = {300, 300};
        Simulation eq(uniform);
        eq.set_thermal_monte_carlo(true);
        eq.run_to_end();
        require(eq.thermal_states()[0].temperature_k == 300 && eq.thermal_states()[1].temperature_k == 300,
                "MC injects equilibrium noise");
        auto real = load_scenario(argv[1]);
        Simulation coupled(real);
        coupled.set_thermal_monte_carlo(true);
        for (int mode = 0; mode < 2; ++mode) {
            if (coupled.can_switch_gas_transport())
                coupled.set_colored_kawasaki(mode == 1);
            for (int i = 0; i < 10; ++i)
                require(coupled.step(), "Coupled fixture ended early");
            require(coupled.thermal_monte_carlo(), "Gas switch changed heat solver");
        }
        coupled.set_thermal_monte_carlo(false);
        require(coupled.step(), "Return to deterministic failed");
        std::cout << "MC heat: analytic mean/time, conservation, variable Cp, boundary/isothermal, tiling, "
                     "retry/checkpoint and independent gas switching passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
