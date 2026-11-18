#include "battery_native/scenario_io.hpp"
#include "battery_native/simulation/simulation.hpp"
#include "battery_native/geometry/control_volume_geometry.hpp"
#include <chrono>
#include <algorithm>
#include <iostream>
#include <cmath>
#include <stdexcept>
int main(int argc, char** argv) {
    try {
        if (argc < 2)
            throw std::runtime_error("cylinder_contract SCENARIO [DURATION]");
        auto s = battery::load_scenario(argv[1]);
        const auto mesh = battery::build_thermal_mesh(s);
        // Full imported surfaces must retain a route/thermal contact for every
        // new square, not just the old polar indices at the start of the array.
        for (std::size_t object = 0; object < s.cells.size(); ++object) {
            const auto& shell = s.cells[object];
            if (shell.shell_contents_id.empty() || !shell.control_volumes) continue;
            const auto count = shell.control_volumes->volumes.size();
            std::vector<bool> openings(count, false), films(count, false);
            bool whole_plate = false;
            for (const auto& ch : s.gas_channels)
                if (ch.shell_object == int(object) && ch.opening.whole_plate) {
                    whole_plate = true;
                    openings.at(ch.shell_thermal_volume) = true;
                }
            bool has_films = false;
            for (const auto& patch : mesh.gas_patches)
                if (patch.channel < 0 && mesh.volumes[patch.volume].object == int(object)) {
                    has_films = true;
                    films.at(patch.volume-mesh.object_offsets[object]) = true;
                }
            if (whole_plate && std::find(openings.begin(), openings.end(), false) != openings.end())
                throw std::runtime_error("Remeshed casing has an unbreakable pixel");
            if (has_films && std::find(films.begin(), films.end(), false) != films.end())
                throw std::runtime_error("Remeshed casing lost a gas thermal contact");
        }
        int cylinders = 0;
        for (const auto& c : s.cells)
            if (c.is_battery) {
                if (c.shape != battery::ShapeKind::Cylinder || !c.control_volumes)
                    throw std::runtime_error("Contract silently compiled to a prism");
                ++cylinders;
                double volume = 0.;
                for (const auto& v : c.control_volumes->volumes)
                    volume += v.measure_m3;
                const double exact =
                    std::acos(-1.) * c.dimensions_m[0] * c.dimensions_m[0] * c.dimensions_m[1];
                if (std::abs(volume / exact - 1) > 1e-12)
                    throw std::runtime_error("Wrong compiled cylinder volume");
            }
        std::cout << "physical cylinders=" << cylinders << " thermal nodes=" << mesh.volumes.size() << "\n";
        if (argc > 2) {
            const double duration = std::stod(argv[2]);
            s.settings.duration_s = duration;
            battery::Simulation sim(s);
            sim.set_colored_kawasaki(true);
            const auto start = std::chrono::steady_clock::now();
            double report = 0.;
            while (sim.time_s() < duration - 1e-9) {
                if (!sim.step(std::min(.1, duration - sim.time_s())))
                    break;
                if (sim.time_s() >= report || sim.time_s() >= duration - 1e-9) {
                    const auto d = sim.process_diagnostics();
                    if (std::abs(d.mass_residual_kg) > 1e-9 || std::abs(d.thermal_residual_j) > 1e-4 ||
                        std::abs(d.chemical_residual_j) > 1e-4 || std::abs(d.oxidizer_residual_kg) > 1e-9)
                        throw std::runtime_error("Curved full model violates conservation");
                    int open = 0;
                    double area = 0.;
                    for (std::size_t i = 0; i < d.channels.size(); ++i)
                        if (s.gas_channels[i].rupture) {
                            open += d.channels[i].opening_fraction > 0.;
                            area += d.channels[i].effective_area_m2;
                        }
                    const double wall =
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                    std::cout << "t=" << sim.time_s() << " Tmax=" << sim.max_temperature_k()
                              << " open=" << open << " area=" << area << " residual=" << d.thermal_residual_j
                              << " realtime=" << sim.time_s() / wall << std::endl;
                    report = sim.time_s() + 10.;
                }
            }
            if (sim.time_s() < duration - 1e-9)
                throw std::runtime_error("Stopped before requested diagnostic endpoint");
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
