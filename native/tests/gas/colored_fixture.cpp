#include "battery_native/scenario_io.hpp"
#include "battery_native/simulation/simulation.hpp"
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <cmath>

using namespace battery;
void require(bool ok, const char* why) {
    if (!ok)
        throw std::runtime_error(why);
}
struct Observation {
    ProcessDiagnostics process;
    double shell_j = 0, wall_s = 0;
    std::uint64_t intervals = 0;
};
Observation run(Scenario s, bool mc, int shell, double dt) {
    // In-memory numerical-reference variants only. Never save over the contract.
    s.settings.duration_s = .005;
    s.settings.max_dt_s = dt;
    s.settings.minimum_dt_s = dt >= .005 ? dt : 0.;
    Simulation sim(s);
    sim.set_colored_kawasaki(mc);
    require(!sim.thermal_monte_carlo(), "Gas audit accidentally enabled thermal MC");
    const double before = sim.cells()[shell].stored_energy_j;
    const auto start = std::chrono::steady_clock::now();
    while (!sim.finished()) {
        require(sim.step(), "Premature end of fixture");
        if (dt >= .005)
            require(sim.last_dt_s() >= dt * (1 - 1e-10), "Internal gas substeps changed outer physical step");
    }
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    const auto d = sim.process_diagnostics();
    require(std::abs(d.mass_residual_kg) < 1e-10 && std::abs(d.thermal_residual_j) < 1e-5 &&
                std::abs(d.chemical_residual_j) < 1e-5 && std::abs(d.oxidizer_residual_kg) < 1e-10,
            "Real fixture conservation");
    const double heat = sim.cells()[shell].stored_energy_j - before;
    require(heat > 0., "Hot gas does not heat its shell contact");
    const auto p = sim.profile();
    std::cout << (mc ? "MC" : "network") << " outer dt=" << dt << " shell gain=" << heat
              << " J; wall=" << wall << " s; last gas intervals=" << p.gas_last_reaction_intervals
              << "; gas dt=" << p.gas_last_reaction_step_s
              << "; attempts=" << p.gas_batches << "; accepted=" << p.kawasaki_events
              << "; thermodynamic rejections=" << p.gas_limited_batches << '\n';
    return {d, heat, wall, p.gas_last_reaction_intervals};
}
int main(int argc, char** argv) {
    try {
        require(argc == 2 || argc == 3 || argc == 4,
                "Expected actual module contract [--diagnostic | --packet fraction | --reference]");
        auto s = load_scenario(argv[1]);
        s.heating_protocols.clear();
        s.electrical_circuit = {};
        for (auto& c : s.cells)
            c.electrical.current_a = 0.;
        int gas = -1, shell = -1;
        for (const auto& contact : s.gas_contacts) {
            if (s.gas_compartments[contact.compartment].thermal_cell >= 0)
                continue;
            for (const auto& port : s.ports)
                if (port.id == contact.port_id && !s.cells[port.cell_index].shell_contents_id.empty()) {
                    gas = contact.compartment;
                    shell = int(port.cell_index);
                    break;
                }
            if (gas >= 0)
                break;
        }
        require(gas >= 0 && shell >= 0, "No gas-shell contact in fixture");
        for (auto& g : s.gas_compartments)
            g.reaction_rate_per_s = 0.;
        auto& hot = s.gas_compartments[gas];
        hot.initial_temperature_k = 800.;
        std::cout << "Controlled hot pulse in " << hot.id << ", shell " << s.cells[shell].id
                  << "; R3 and heater disabled; geometry unchanged\n";
        if (argc == 3 && std::string(argv[2]) == "--reference") {
            const auto coarse = run(s, false, shell, .000008);
            const auto fine = run(s, false, shell, .0000016);
            const auto finest = run(s, false, shell, .00000032);
            std::cout << "Reference refinement: " << coarse.shell_j << " -> " << fine.shell_j
                      << " -> " << finest.shell_j << " J\n";
            require(std::abs(fine.shell_j / finest.shell_j - 1.) < .03,
                    "Hot fixture reference is not time-converged");
            return 0;
        }
        if (argc == 4 && std::string(argv[2]) == "--packet") {
            s.gas_model.kawasaki_packet_fraction = std::stod(argv[3]);
            std::cout << "Packet fraction=" << s.gas_model.kawasaki_packet_fraction
                      << "; direction memory=" << s.gas_model.directional_inertia << std::endl;
            run(s, true, shell, .005);
            return 0;
        }
        if (argc == 3 && std::string(argv[2]) == "--diagnostic") {
            std::cout << "Memory=" << s.gas_model.directional_inertia << "; original packet fraction="
                      << s.gas_model.kawasaki_packet_fraction << std::endl;
            for (double fraction : {.003125, .0003125}) {
                s.gas_model.kawasaki_packet_fraction = fraction;
                std::cout << "Packet fraction=" << fraction << std::endl;
                run(s, true, shell, .005);
            }
            s.gas_model.max_fraction_per_step = .001;
            std::cout << "Refined turnover fraction=.001" << std::endl;
            run(s, true, shell, .005);
            run(s, false, shell, .0000016);
            return 0;
        }
        const auto a = run(s, false, shell, .005), b = run(s, true, shell, .005),
                   fine = run(s, false, shell, .001);
        std::cout << "Shell heat ratio to refined network: coarse=" << a.shell_j / fine.shell_j
                  << " MC=" << b.shell_j / fine.shell_j << '\n';
        const auto finer = run(s, false, shell, .0002), finest = run(s, false, shell, .00004),
                   mc_fine = run(s, true, shell, .001);
        std::cout << "Further reference shell heat: " << finer.shell_j << " -> " << finest.shell_j
                  << " J; refined outer MC=" << mc_fine.shell_j << " J\n";
        run(s, false, shell, .000008);
        const auto reference_coarse = run(s, false, shell, .0000016);
        const auto reference = run(s, false, shell, .00000032);
        require(std::abs(reference.shell_j / reference_coarse.shell_j - 1.) < .03,
                "Hot fixture reference is not time-converged");
        constexpr int samples = 8;
        double sum = 0., sumsq = 0.;
        for (int seed = 0; seed < samples; ++seed) {
            s.gas_model.kawasaki_seed = 517 + seed;
            const auto sample = run(s, true, shell, .005);
            sum += sample.shell_j;
            sumsq += sample.shell_j * sample.shell_j;
        }
        const double mean = sum / samples;
        const double sem = std::sqrt(std::max(0., sumsq / samples - mean * mean) / (samples - 1));
        std::cout << "Hot fixture ensemble heat=" << mean << " J, standard error=" << sem
                  << " J, refined network=" << reference.shell_j << " J\n";
        require(std::abs(mean - reference.shell_j) < .05 * reference.shell_j + 4 * sem,
                "Hot fixture MC mean disagrees with refined network beyond sampling uncertainty");
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
