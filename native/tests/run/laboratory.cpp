#include "battery_native/contracts/experiment_contract.hpp"
#include "battery_native/contracts/experiment_editing.hpp"
#include "battery_native/scenario_document.hpp"
#include "battery_native/simulation/simulation.hpp"
#include <nlohmann/json.hpp>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <cmath>
using J = nlohmann::json;
void require(bool b, const char* message) {
    if (!b)
        throw std::runtime_error(message);
}
int main(int argc, char** argv) {
    try {
        if (argc != 2)
            throw std::runtime_error("Expected laboratory contract");
        std::ifstream in(argv[1]);
        J doc;
        in >> doc;
        auto untitled = battery::prepare_new_laboratory(doc);
        require(untitled.at("id") == "untitled-laboratory", "prepare_new_laboratory id");
        require(untitled.at("name") == "Untitled laboratory", "prepare_new_laboratory name");
        auto two = battery::duplicate_battery(doc, "B");
        require(two["assembly"]["batteries"].size() == 2, "Duplicate failed");
        const auto preset_path =
            std::filesystem::path(argv[1]).parent_path() / "batteries" / "lg-inr18650hg2.json";
        if (std::filesystem::exists(preset_path)) {
            J preset;
            std::ifstream(preset_path) >> preset;
            // Seed the starter cell first so the duplicated instance inherits a coherent shell law.
            untitled = battery::apply_battery_model_preset(untitled, preset, 0, "B");
            auto placed = battery::add_battery_from_preset(untitled, preset, "B", {0.05, 0.0, 0.0});
            require(placed["assembly"]["batteries"].size() == 2, "add_battery_from_preset count");
            const auto& second = placed["assembly"]["batteries"].back();
            require(second.at("model_id") == preset.at("id"), "preset applied to new cell");
            require(std::abs(second.at("pose").at("position_m").at(0).get<double>() - 0.05) < 1e-12,
                    "explicit placement");
            auto placed_scenario = battery::scenario_from_json(battery::compile_experiment(placed));
            placed_scenario.settings.duration_s = .02;
            battery::Simulation placed_sim(placed_scenario);
            placed_sim.run_to_end();
            require(std::abs(placed_sim.energy_balance_residual_j()) < 1e-7,
                    "Catalog placement CUDA energy balance");
            const auto samsung_path = preset_path.parent_path() / "samsung-inr21700-30t.json";
            if (std::filesystem::exists(samsung_path)) {
                J samsung;
                std::ifstream(samsung_path) >> samsung;
                const auto original_pose = placed["assembly"]["batteries"].back().at("pose");
                auto replaced = battery::apply_battery_model_preset(
                    placed, samsung, 0, second.at("id").get<std::string>());
                require(replaced["assembly"]["batteries"].back().at("pose") == original_pose,
                        "Changing model moved the battery");
                auto replaced_scenario = battery::scenario_from_json(battery::compile_experiment(replaced));
                replaced_scenario.settings.duration_s = .02;
                battery::Simulation replaced_sim(replaced_scenario);
                replaced_sim.run_to_end();
                require(std::abs(replaced_sim.energy_balance_residual_j()) < 1e-7,
                        "Changing battery model CUDA energy balance");
            }
            auto demo = battery::add_external_heater(placed, second.at("id").get<std::string>(), "wrap", 5,
                                                     500, 5, false, .1);
            (void)battery::compile_experiment(demo);

            const auto models_root =
                std::filesystem::path(argv[1]).parent_path().parent_path() / "battery-models";
            const auto chem_path = models_root / "lg-inr18650hg2-runaway-chemistry-v1.json";
            const auto fixture_path = models_root / "lg-inr18650hg2-runaway-fixture-arc-ftrc-v1.json";
            if (std::filesystem::exists(chem_path) && std::filesystem::exists(fixture_path)) {
                J chem, fixture;
                std::ifstream(chem_path) >> chem;
                std::ifstream(fixture_path) >> fixture;
                // Chemistry overlay alone must compile; fixture shell remesh is fixture-specific.
                auto layered = battery::apply_law_layers(untitled, preset, chem, J(), 0, "B");
                require(layered["battery_models"][0]["contents"]["conversion"].at("degradation_rate_per_s") ==
                            chem.at("conversion").at("degradation_rate_per_s"),
                        "chemistry overlay");
                auto flattened = battery::overlay_fixture_mechanical(preset, fixture);
                require(flattened["vents"][0]["channel"].at("opening_pressure_pa") ==
                            fixture.at("mechanical_valve").at("opening_pressure_pa"),
                        "fixture valve overlay");
                require(flattened["shell"].at("thickness_m") ==
                            fixture.at("shell_from_ftrc").at("thickness_m"),
                        "fixture shell overlay");
                auto aged = battery::apply_aging_transfer_state(layered, "B", "Fresh");
                require(aged["assembly"]["batteries"][0]["initial_state"].at("aging_fraction") == 0.0,
                        "Fresh aging");
            }
            // Pouch on the original prismatic laboratory cell (before cylinder preset).
            auto pouch_base = battery::prepare_new_laboratory(doc);
            auto pouch = battery::set_battery_geometry(pouch_base, "B", "pouch", {.005, .033, .059});
            require(pouch["battery_models"].back().at("geometry").at("kind") == "pouch", "pouch kind");
            (void)battery::compile_experiment(pouch);
        }
        auto cylinder = battery::set_battery_geometry(doc, "B", "cylinder", {.009, .065});
        auto cylindrical_scenario = battery::scenario_from_json(battery::compile_experiment(cylinder));
        cylindrical_scenario.settings.duration_s = .02;
        battery::Simulation cylindrical(cylindrical_scenario);
        cylindrical.run_to_end();
        require(std::abs(cylindrical.energy_balance_residual_j()) < 1e-7,
                "Cylinder approximation heat balance failed");
        auto heated = battery::add_external_heater(doc, "B", "+x", 5, 500, 5, false, .1);
        auto compiled = battery::compile_experiment(heated);
        auto s = battery::scenario_from_json(compiled);
        require(s.interfaces.back().port_b == "B:case:+x:outer", "Heater bypassed casing");
        s.settings.duration_s = 1;
        battery::Simulation sim(s);
        sim.run_to_end();
        require(sim.joule_energy_j() > 5 && sim.joule_energy_j() < 5.1, "Heater/circuit power ledger wrong");
        require(std::abs(sim.energy_balance_residual_j()) < 1e-7, "External heat balance failed");
        require(sim.cells()[0].temperature_k > 298.15, "No heat reached the battery");
        auto controlled = battery::add_external_heater(doc, "B", "-x", 5, 500, 5, true, .1);
        s = battery::scenario_from_json(battery::compile_experiment(controlled));
        s.settings.duration_s = .1;
        battery::Simulation control(s);
        control.run_to_end();
        require(control.heating_protocol_states().size() == 1, "Controller not connected");
        require(control.joule_energy_j() > 0, "Controller does not heat");
        require(doc["assembly"]["passive_cells"].empty(), "Editing mutated source snapshot");
        std::cout << "Laboratory: new-lab/add-preset, duplicate, external casing contact, "
                     "controlled/constant heater, CUDA circuit and balance passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
