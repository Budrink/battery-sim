#include "battery_native/contracts/datasheet_builder.hpp"
#include "battery_native/contracts/experiment_contract.hpp"
#include "battery_native/contracts/experiment_editing.hpp"
#include "battery_native/scenario_document.hpp"
#include <nlohmann/json.hpp>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
using J = nlohmann::json;

void require(bool ok, const std::string& msg) {
    if (!ok)
        throw std::runtime_error(msg);
}

void close(double a, double b, double rel_tol, const std::string& msg) {
    const double scale = std::max({1.0, std::abs(a), std::abs(b)});
    if (std::abs(a - b) > rel_tol * scale)
        throw std::runtime_error(msg + " (got " + std::to_string(a) + ", expected " + std::to_string(b) + ")");
}

J read_json_file(const std::filesystem::path& p) {
    std::ifstream in(p);
    if (!in)
        throw std::runtime_error("Cannot open " + p.string());
    J j;
    in >> j;
    return j;
}

template <class Fn>
void expect_throws(Fn&& fn, const std::string& label) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception&) {
        threw = true;
    }
    require(threw, "Expected exception for: " + label);
}
} // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 3,
                "Expected <examples/contracts/batteries/a123-anr26650m1-b.json> <examples/contracts/laboratory-current.json>");
        const J a123 = read_json_file(argv[1]);
        const J starter = battery::prepare_new_laboratory(read_json_file(argv[2]));

        // 1) Client 280 Ah Aluminum Prismatic LFP (EVE LF280K-class) built from A123 calibrated LFP donor
        const J lf280k_spec = {
            {"id", "eve-lf280k-lfp"},
            {"label", "EVE LF280K 280Ah LFP"},
            {"geometry_kind", "prismatic"},
            {"outer_dimensions_mm", {71.7, 173.7, 207.2}},
            {"shell_material", "aluminum"},
            {"wall_thickness_mm", 0.8},
            {"capacity_ah", 280.0},
            {"nominal_voltage_v", 3.2},
            {"mass_g", 5420.0},
            {"resistance_mohm", 0.25},
            {"resistance_kind", "acir_1khz"},
            {"vent_pressure_mpa", 0.65},
        };
        const J lf280k_built = battery::build_battery_from_datasheet_with_summary(a123, lf280k_spec);
        const J& lf280k = lf280k_built.at("model");
        const J& dr = lf280k_built.at("derived");

        require(lf280k.at("id") == "eve-lf280k-lfp", "Custom id mismatch");
        require(lf280k.at("geometry").at("kind") == "prismatic", "Geometry kind mismatch");
        require(lf280k.at("provenance").at("status") == "mixed", "Derived cell status must be mixed");

        // Intensive LFP R1/R2 & R(T) laws must remain untouched from calibrated A123 donor
        close(lf280k.at("contents").at("conversion").at("net_heat_j_per_kg").get<double>(),
              a123.at("contents").at("conversion").at("net_heat_j_per_kg").get<double>(), 1e-12,
              "Intensive net_heat_j_per_kg altered");
        close(lf280k.at("contents").at("electrical").at("temperature_log_slope_per_k").get<double>(), -0.0213, 1e-12,
              "Intensive R(T) slope altered");

        // Exact capacity & electrical energy
        close(lf280k.at("contents").at("electrical").at("nominal_capacity_coulomb").get<double>(), 280.0 * 3600.0, 1e-9,
              "Nominal capacity coulomb mismatch");
        close(lf280k.at("contents").at("conversion").at("full_charge_energy_j").get<double>(), 280.0 * 3600.0 * 3.2,
              1e-9, "Full charge electrical energy mismatch");

        // ACIR 1 kHz -> 1-RC total DC resistance: R0_eff = (1 - alpha) * R_tot must equal 0.25 mOhm
        const double alpha = lf280k.at("contents").at("electrical").at("polarization_resistance_fraction").get<double>();
        const double r_tot = lf280k.at("contents").at("electrical").at("resistance_ohm").get<double>();
        close(r_tot * (1.0 - alpha) * 1000.0, 0.25, 1e-9, "ACIR 1 kHz to R0_eff mapping mismatch");
        require(dr.at("pore_volume_fraction").get<double>() > 0.08, "Expected healthy free pore fraction for LF280K");

        // Apply to experiment and verify full contract compilation + scenario parsing
        const J exp_lf280k = battery::apply_battery_datasheet(starter, a123, lf280k_spec, 0);
        const J compiled_lf280k = battery::compile_experiment(exp_lf280k);
        const auto scene_lf280k = battery::scenario_from_json(compiled_lf280k);
        require(!scene_lf280k.cells.empty(), "Compiled LF280K scenario has no cells");

        // 2) Client 21700 steel cylindrical LFP (DCIR directly)
        const J cyl21700_spec = {
            {"id", "client-21700-lfp"},
            {"geometry_kind", "cylinder"},
            {"diameter_mm", 21.0},
            {"height_mm", 70.0},
            {"shell_material", "steel"},
            {"wall_thickness_mm", 0.22},
            {"capacity_ah", 4.0},
            {"nominal_voltage_v", 3.25},
            {"mass_g", 68.0},
            {"resistance_mohm", 18.0},
            {"resistance_kind", "dcir"},
        };
        const J cyl_built = battery::build_battery_from_datasheet_with_summary(a123, cyl21700_spec);
        close(cyl_built.at("model").at("contents").at("electrical").at("resistance_ohm").get<double>(), 0.018, 1e-12,
              "DCIR resistance mismatch");
        const J exp_cyl = battery::apply_battery_datasheet(starter, a123, cyl21700_spec, 0);
        (void)battery::scenario_from_json(battery::compile_experiment(exp_cyl));

        // 3) Client Pouch LFP (laminate shell, explicit dimensions)
        const J pouch_spec = {
            {"id", "client-pouch-20ah"},
            {"geometry_kind", "pouch"},
            {"thickness_mm", 8.0},
            {"width_mm", 90.0},
            {"height_mm", 180.0},
            {"shell_material", "pouch_laminate"},
            {"capacity_ah", 20.0},
            {"nominal_voltage_v", 3.2},
            {"mass_g", 260.0},
        };
        const J exp_pouch = battery::apply_battery_datasheet(starter, a123, pouch_spec, 0);
        (void)battery::scenario_from_json(battery::compile_experiment(exp_pouch));

        // 4) Volume-only fallback (when capacity_ah, mass_g, resistance_mohm are omitted)
        const J vol_only_spec = {
            {"id", "vol-fallback-cyl"},
            {"geometry_kind", "cylinder"},
            {"diameter_mm", 32.0},
            {"height_mm", 70.0},
        };
        const J vol_built = battery::build_battery_from_datasheet_with_summary(a123, vol_only_spec);
        require(vol_built.at("derived").at("capacity_ah").get<double>() > 3.5,
                "32700 volume fallback capacity should exceed 26650 2.5 Ah");
        require(vol_built.at("derived").at("resistance_dc_mohm").get<double>() < 42.4,
                "32700 volume fallback resistance should be lower than 26650");

        // 5) Reject invalid physical datasheets
        expect_throws(
            [&] {
                J bad = cyl21700_spec;
                bad["mass_g"] = 5.0; // smaller than steel can mass
                (void)battery::build_battery_from_datasheet(a123, bad);
            },
            "mass_g below shell mass");
        expect_throws(
            [&] {
                J bad = cyl21700_spec;
                bad["mass_g"] = 250.0; // impossibly dense (> 10 g/cm3)
                (void)battery::build_battery_from_datasheet(a123, bad);
            },
            "impossible density exceeding pore volume");
        expect_throws(
            [&] {
                J bad = cyl21700_spec;
                bad["wall_thickness_mm"] = 12.0; // thicker than radius
                (void)battery::build_battery_from_datasheet(a123, bad);
            },
            "wall thicker than cell");
        expect_throws(
            [&] {
                J bad = cyl21700_spec;
                bad["resistance_kind"] = "unknown";
                (void)battery::build_battery_from_datasheet(a123, bad);
            },
            "unknown resistance_kind");

        std::cout << "datasheet_builder tests passed (LF280K prismatic, 21700 steel, 20Ah pouch, fallback, errors)\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
