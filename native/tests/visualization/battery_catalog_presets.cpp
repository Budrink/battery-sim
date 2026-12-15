#include "battery_native/contracts/experiment_contract.hpp"
#include "battery_native/contracts/experiment_editing.hpp"
#include "battery_native/scenario_document.hpp"
#include "battery_native/simulation/simulation.hpp"
#include "battery_ui/battery_catalog.hpp"
#include "battery_ui/editor_document.hpp"
#include <nlohmann/json.hpp>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <stdexcept>

namespace {
void require(bool ok, const std::string& message) {
    if (!ok)
        throw std::runtime_error(message);
}
} // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 3, "Expected <examples/contracts/batteries> <examples/contracts/laboratory-demo.json>");
        const std::filesystem::path catalog_dir = argv[1];
        const std::filesystem::path starter_path = argv[2];

        battery::ui::BatteryCatalog catalog;
        catalog.refresh(catalog_dir);
        require(catalog.error().empty(), "Catalog refresh error: " + catalog.error());
        require(catalog.entries().size() >= 9, "Expected at least 9 ready-made battery presets");

        const std::set<std::string> expected_ids = {
            "lg-inr18650hg2",
            "panasonic-ncr18650b",
            "panasonic-ncr18650pf",
            "samsung-inr21700-30t",
            "a123-anr26650m1-b",
            "kokam-slpb533459h4",
            "turnigy-graphene-5000mah-65c",
            "lg-e66",
            "kwak-inr21700-50e",
        };
        std::set<std::string> seen_ids;

        battery::ui::EditorDocument doc;
        doc.load(starter_path);
        const auto base_draft = doc.draft;

        for (const auto& entry : catalog.entries()) {
            seen_ids.insert(entry.id);
            require(entry.model.at("format") == "battery-sim.battery" && entry.model.at("version") == 1,
                    "Invalid preset format for " + entry.id);
            const std::string status = entry.model.at("provenance").at("status").get<std::string>();
            require(status == "mixed" || status == "calibrated",
                    "Preset provenance status must be mixed or calibrated for " + entry.id);
            require(!entry.model.at("provenance").at("notes").get<std::string>().empty(),
                    "Preset provenance notes empty for " + entry.id);
            if (entry.id != "fsri30-18650-selfheat059") {
                const auto& el = entry.model.at("contents").at("electrical");
                const double alpha = el.at("polarization_resistance_fraction").get<double>();
                const double tau = el.at("polarization_tau_s").get<double>();
                require(alpha > 0.0 && alpha < 1.0 && tau > 0.0,
                        "Expected calibrated 1-RC relaxation parameters for commercial preset " + entry.id);
            }

            // Apply to model slot 0 in laboratory-demo (single cell in 1L cavity) and step on CUDA.
            const auto updated = battery::apply_battery_model_preset(base_draft, entry.model, 0);
            require(updated.at("battery_models").at(0).at("id") == entry.id,
                    "Model slot ID did not update for " + entry.id);
            require(updated.at("assembly").at("batteries").at(0).at("model_id") == entry.id,
                    "Battery instance model_id did not update for " + entry.id);

            const auto compiled = battery::compile_experiment(updated);
            const auto scene = battery::scenario_from_json(compiled);
            battery::Simulation sim(scene);
            for (int step = 0; step < 3; ++step)
                sim.step();
            require(std::isfinite(sim.time_s()) && sim.time_s() > 0.,
                    "CUDA step failed to advance for preset " + entry.id);
            std::cout << "Preset OK on CUDA: " << entry.id << " ("
                      << entry.model.at("geometry").at("kind").get<std::string>() << ", t=" << sim.time_s()
                      << " s)\n";
        }

        for (const auto& id : expected_ids)
            require(seen_ids.contains(id), "Missing expected battery preset in catalog: " + id);

        // Verify single-instance isolation on a 2-battery draft: applying a preset to B_1 keeps B on its original model.
        const auto two_cells = battery::duplicate_battery(base_draft, "B");
        const auto hg2 = catalog.entries().front().model;
        const auto s30t = std::find_if(catalog.entries().begin(), catalog.entries().end(),
                                       [](const auto& e) { return e.id == "samsung-inr21700-30t"; })
                              ->model;
        const auto both_hg2 = battery::apply_battery_model_preset(two_cells, hg2, 0);
        const auto mixed = battery::apply_battery_model_preset(both_hg2, s30t, 0, "B_1");
        require(mixed.at("battery_models").size() == 2, "Single-cell preset did not isolate into second model slot");
        require(mixed.at("assembly").at("batteries").at(0).at("model_id") == hg2.at("id") &&
                    mixed.at("assembly").at("batteries").at(1).at("model_id") == "samsung-inr21700-30t",
                "Mixed-model assignment corrupted sibling battery");
        battery::Simulation mixed_sim(battery::scenario_from_json(battery::compile_experiment(mixed)));
        mixed_sim.step();
        require(mixed_sim.time_s() > 0., "Mixed HG2 + 30T CUDA step failed");

        // 1) Verify HG2 working electro-thermal charging + 1-RC relaxation + KIT cycling degradation at 25 C on CUDA:
        //    6 A (2C) charge for 180 s (1080 C = 0.10 nominal 3.0 Ah charge, 3 * tau_RC) from 0% SOC.
        auto base_1x1x1 = base_draft;
        base_1x1x1["numerics"]["batteries"]["B"]["divisions"] = {1, 1, 1};
        auto hg2_cycle_exp = battery::apply_battery_model_preset(base_1x1x1, hg2, 0);
        require(hg2.at("revision") == "preset-v6-stochastic-v1", "Expected unified lifecycle + 1-RC + Peltier preset-v6 for HG2");
        require(hg2.at("contents").at("electrical").contains("entropic_soc_response"),
                "Expected SOC-dependent Peltier entropic_soc_response on HG2 preset-v6");
        require(s30t.at("contents").at("electrical").contains("soc_log_response"),
                "Expected SOC-dependent impedance soc_log_response on 30T preset-v3");
        require(std::abs(hg2.at("contents").at("electrical").at("polarization_tau_s").get<double>() - 60.0) < 1e-9,
                "HG2 1-RC polarization_tau_s must be 60 s");
        require(std::abs(hg2.at("shell").at("thickness_m").get<double>() - 0.00015) < 1e-12,
                "HG2 shell thickness must be 150 um per NREL BFD v2");
        hg2_cycle_exp["assembly"]["batteries"][0]["initial_state"]["charged_fraction"] = 0.0;
        hg2_cycle_exp["conditions"]["source_drives"][0]["current_a"] = 6.0;
        hg2_cycle_exp["numerics"]["simulation"]["duration_s"] = 180.0;
        hg2_cycle_exp["numerics"]["simulation"]["max_dt_s"] = 0.05;
        battery::Simulation cycle_sim(battery::scenario_from_json(battery::compile_experiment(hg2_cycle_exp)));
        cycle_sim.run_to_end();
        require(std::abs(cycle_sim.energy_balance_residual_j()) < 1e-4 &&
                    std::abs(cycle_sim.chemical_balance_residual_j()) < 1e-4,
                "HG2 2C charge/aging CUDA run violated energy or chemical ledger");
        const auto& cyc_ts = cycle_sim.thermal_states().front();
        const auto& cyc_es = cycle_sim.electrical_states().front();
        const double m0 = hg2.at("contents").at("conversion").at("mass_kg").get<double>();
        const double soc_gained = cyc_ts.healthy_charged_kg / m0;
        const double deg_frac = cyc_ts.degraded_mass_kg / m0;
        const double inert_share = cyc_ts.residue_kg / std::max(1e-15, cyc_ts.degraded_mass_kg);
        std::cout << "HG2 2C charging+RC+aging check (180 s): dSOC=" << soc_gained
                  << ", dD_cycle=" << deg_frac << " (inert_SEI_share=" << inert_share
                  << "), I_R1=" << cyc_es.polarization_current_a
                  << " A, T_end=" << (cyc_ts.temperature_k - 273.15)
                  << " C, Joule=" << cycle_sim.joule_energy_j() << " J\n";
        require(soc_gained > 0.094 && soc_gained < 0.097, "HG2 reversible charge acceptance mismatch");
        require(deg_frac > 8.5e-5 && deg_frac < 9.3e-5, "HG2 KIT charge-induced R1 aging hazard mismatch");
        require(inert_share > 0.97, "HG2 room-temperature cycling aging must form >97% inert SEI");
        require(cyc_es.polarization_current_a > 5.65 && cyc_es.polarization_current_a < 5.75,
                "HG2 1-RC polarization current at 3*tau (180 s) must reach 6*(1-exp(-3)) ~= 5.70 A");
        require(cycle_sim.joule_energy_j() > 205.0 && cycle_sim.joule_energy_j() < 240.0,
                "HG2 1-RC 180 s ramp-up Joule heating mismatch");

        // 1b) Verify HG2 10 A, 10 s short pulse + 180 s rest relaxation on CUDA (R0=20.19 mOhm vs DC 46.05 mOhm):
        auto hg2_pulse_exp = hg2_cycle_exp;
        hg2_pulse_exp["assembly"]["electrical_circuit"] = {
            {"mode", "unmapped_drives"}, {"nodes", nlohmann::json::array()}, {"branches", nlohmann::json::array()}};
        hg2_pulse_exp["conditions"]["source_drives"] = nlohmann::json::array();
        hg2_pulse_exp["conditions"]["electrical_drives"] = nlohmann::json::array(
            {{{"cell_id", "B"},
              {"current_profile_a",
               nlohmann::json::array({{0.0, 10.0}, {10.0, 10.0}, {10.001, 0.0}, {190.0, 0.0}})},
              {"voltage_profile_v", nlohmann::json::array({{0.0, 4.2}, {190.0, 4.2}})}}});
        hg2_pulse_exp["numerics"]["simulation"]["duration_s"] = 190.0;
        hg2_pulse_exp["numerics"]["simulation"]["max_dt_s"] = 0.5;
        battery::Simulation pulse_sim(battery::scenario_from_json(battery::compile_experiment(hg2_pulse_exp)));
        while (pulse_sim.time_s() < 10.0 - 1e-9)
            pulse_sim.step(std::min(0.5, 10.0 - pulse_sim.time_s()));
        const double q_pulse_10s = pulse_sim.joule_energy_j();
        pulse_sim.run_to_end();
        const double q_pulse_after_rest = pulse_sim.joule_energy_j();
        std::cout << "HG2 10 A x 10 s pulse+rest on CUDA: Q_10s=" << q_pulse_10s
                  << " J, Q_after_rest=" << q_pulse_after_rest << " J (vs legacy DC 46.05 J)\n";
        require(q_pulse_10s > 20.1 && q_pulse_10s < 20.7,
                "HG2 10 A x 10 s active pulse heat should be ~20.4 J (not 46.05 J DC)");
        require(q_pulse_after_rest > q_pulse_10s + 1.6 && q_pulse_after_rest < 22.5,
                "HG2 post-pulse relaxation did not release ~1.8 J stored diffusion energy during rest");
        require(std::abs(pulse_sim.energy_balance_residual_j()) < 1e-4,
                "HG2 pulse+rest CUDA run violated strict thermal ledger");

        // 2) Verify autonomous quasi-adiabatic HWS-ARC self-heating, 1.5 MPa venting (~165 C) & explosion (~610 C):
        //    100% SOC HG2 placed at 160 C (433.15 K) with ZERO external heater in an inert nitrogen ARC vessel.
        auto hg2_arc_exp = battery::apply_battery_model_preset(base_1x1x1, hg2, 0);
        const double t_arc0_k = 273.15 + 160.0;
        hg2_arc_exp["assembly"]["batteries"][0]["initial_state"]["charged_fraction"] = 1.0;
        hg2_arc_exp["assembly"]["batteries"][0]["initial_state"]["temperature_k"] = t_arc0_k;
        hg2_arc_exp["assembly"]["batteries"][0]["initial_state"]["shell_temperature_k"] = t_arc0_k;
        for (auto& g : hg2_arc_exp["assembly"]["gas_network"]["compartments"]) {
            if (g.contains("local_equilibrium")) {
                const double pv = g.at("volume_m3").get<double>();
                g["initial_temperature_k"] = t_arc0_k;
                g["initial_mass_kg"] = 101325.0 * pv / (287.0 * t_arc0_k);
                g["initial_oxidizer_mass_fraction"] = 0.0;
            } else if (g.at("id") == "cavity") {
                g["volume_m3"] = 0.5;
                g["initial_mass_kg"] = 101325.0 * 0.5 / (287.0 * 298.15);
                g["initial_oxidizer_mass_fraction"] = 0.0;
            }
        }
        hg2_arc_exp["conditions"]["source_drives"][0]["current_a"] = 0.0;
        hg2_arc_exp["numerics"]["simulation"]["duration_s"] = 1200.0;
        hg2_arc_exp["numerics"]["simulation"]["max_dt_s"] = 0.10;
        hg2_arc_exp["numerics"]["simulation"]["minimum_dt_s"] = 0.005;
        battery::Simulation arc_sim(battery::scenario_from_json(battery::compile_experiment(hg2_arc_exp)));
        arc_sim.run_to_end();
        const auto arc_diag = arc_sim.process_diagnostics();
        require(std::abs(arc_sim.energy_balance_residual_j()) < 1e-2 &&
                    std::abs(arc_sim.chemical_balance_residual_j()) < 1e-2,
                "HG2 autonomous HWS-ARC CUDA run violated energy or chemical ledger");
        const double arc_peak_c = arc_sim.max_temperature_k() - 273.15;
        bool vent_opened = false;
        for (const auto& ch : arc_diag.channels)
            vent_opened |= ch.open;
        std::cout << "HG2 autonomous HWS-ARC check (from 160 C, zero heater): vent_opened=" << vent_opened
                  << ", T_peak=" << arc_peak_c << " C, E_res=" << arc_sim.energy_balance_residual_j() << " J\n";
        require(vent_opened, "HG2 top safety vent failed to open during autonomous HWS-ARC runaway");
        require(arc_peak_c > 575.0 && arc_peak_c < 650.0,
                "HG2 adiabatic ARC peak temperature mismatch vs IFPEN/INERIS (~615 C)");

        // 3) Verify NREL BFD v2 S-FTRC 100% SOC forced-heater calorimetry & vented gas+vapor yield on CUDA:
        auto hg2_ftrc_exp = battery::apply_battery_model_preset(base_1x1x1, hg2, 0);
        hg2_ftrc_exp["assembly"]["batteries"][0]["initial_state"]["charged_fraction"] = 1.0;
        hg2_ftrc_exp["assembly"]["batteries"][0]["initial_state"]["precursor_fraction"] = 0.0;
        for (auto& g : hg2_ftrc_exp["assembly"]["gas_network"]["compartments"]) {
            if (g.contains("local_equilibrium")) {
                g["initial_oxidizer_mass_fraction"] = 0.0;
            } else if (g.at("id") == "cavity") {
                g["volume_m3"] = 0.5;
                g["initial_mass_kg"] = 101325.0 * 0.5 / (287.0 * 298.15);
                g["initial_oxidizer_mass_fraction"] = 0.0;
            }
        }
        hg2_ftrc_exp["conditions"]["source_drives"][0]["current_a"] = 0.0;
        hg2_ftrc_exp = battery::add_external_heater(hg2_ftrc_exp, "B", "wrap", 940.0, 2000.0, 15.0,
                                                    false, 1.0, 900.0, 1000.0, true);
        hg2_ftrc_exp["numerics"]["simulation"]["duration_s"] = 70.0;
        hg2_ftrc_exp["numerics"]["simulation"]["max_dt_s"] = 0.01;
        hg2_ftrc_exp["numerics"]["simulation"]["minimum_dt_s"] = 0.005;

        battery::Simulation ftrc_sim(battery::scenario_from_json(battery::compile_experiment(hg2_ftrc_exp)));
        ftrc_sim.run_to_end();
        const auto diag = ftrc_sim.process_diagnostics();
        require(std::abs(ftrc_sim.energy_balance_residual_j()) < 1e-3 &&
                    std::abs(ftrc_sim.chemical_balance_residual_j()) < 1e-3,
                "HG2 FTRC CUDA replay violated energy or chemical ledger");
        double evaporated_kg = 0.0, r2_gas_kg = 0.0;
        for (const auto& ts : ftrc_sim.thermal_states()) {
            evaporated_kg += ts.evaporated_kg - ts.condensed_kg;
            r2_gas_kg += ts.r2_generated_gas_kg;
        }
        double vented_chemical_j = 0.0;
        for (const auto& gs : diag.gas)
            vented_chemical_j += gs.chemical_j;

        const double r2_solid_kj = ftrc_sim.released_energy_j() / 1000.0;
        const double net_incell_kj = r2_solid_kj - evaporated_kg * 500.0; // net of 500 kJ/kg latent heat
        const double gas_chem_kj = vented_chemical_j / 1000.0;
        const double net_total_kj = net_incell_kj + gas_chem_kj;
        const double total_gas_vapor_g = (evaporated_kg + r2_gas_kg) * 1000.0;
        std::cout << "HG2 NREL FTRC CUDA runaway check: solid_gross=" << r2_solid_kj
                  << " kJ (net_incell=" << net_incell_kj << " kJ), gas_chem=" << gas_chem_kj
                  << " kJ, net_total=" << net_total_kj << " kJ, evap=" << (evaporated_kg * 1000.)
                  << " g, r2_gas=" << (r2_gas_kg * 1000.) << " g, total_gas_vapor=" << total_gas_vapor_g
                  << " g, E_res=" << ftrc_sim.energy_balance_residual_j()
                  << " J, C_res=" << ftrc_sim.chemical_balance_residual_j() << " J\n";
        require(total_gas_vapor_g > 9.4 && total_gas_vapor_g < 10.2,
                "HG2 vented gas+vapor mass mismatch vs NREL FTRC (~9.75-9.98 g)");
        require(net_total_kj > 63.0 && net_total_kj < 65.8,
                "HG2 net runaway energy mismatch vs NREL FTRC (~64.44 kJ fit / 63.34 kJ held-out Run104)");
        require(net_incell_kj > 26.8 && net_incell_kj < 29.6,
                "HG2 net in-cell R2 heat mismatch (~28.2 kJ)");

        std::cout << "All " << catalog.entries().size()
                  << " ready-made battery presets validated & stepped on CUDA\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
