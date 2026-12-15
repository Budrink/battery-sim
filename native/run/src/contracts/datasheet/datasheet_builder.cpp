#include "battery_native/contracts/datasheet_builder.hpp"
#include "battery_native/contracts/experiment_contract.hpp"
#include "battery_native/contracts/experiment_editing.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace battery {
namespace {
using J = nlohmann::json;

constexpr double kPi = 3.14159265358979323846;
constexpr double kReactantDensityKgM3 = 2300.0;
constexpr double kDefaultContentsCpJKgK = 1100.0;

double positive_number(const J& obj, const std::string& key) {
    if (!obj.contains(key) || !obj.at(key).is_number())
        throw std::invalid_argument("Datasheet field '" + key + "' must be a positive number");
    const double v = obj.at(key).get<double>();
    if (!std::isfinite(v) || v <= 0.0)
        throw std::invalid_argument("Datasheet field '" + key + "' must be finite and positive");
    return v;
}

std::string sanitize_id(const std::string& raw, const std::string& fallback) {
    std::string out;
    out.reserve(std::min<std::size_t>(raw.size(), 128));
    for (unsigned char ch : raw) {
        if (std::isalnum(ch) || ch == '-' || ch == '_') {
            out.push_back(static_cast<char>(ch));
        } else if (std::isspace(ch) || ch == '.' || ch == '/') {
            if (!out.empty() && out.back() != '-')
                out.push_back('-');
        }
        if (out.size() >= 128)
            break;
    }
    while (!out.empty() && out.back() == '-')
        out.pop_back();
    return out.empty() ? fallback : out;
}

struct ShellSpec {
    std::string material_id;
    double density_kg_m3 = 7850.0;
    double specific_heat_j_kg_k = 500.0;
    std::array<double, 3> conductivity_w_m_k{15.0, 15.0, 15.0};
    double default_wall_mm = 0.25;
    double default_vent_mpa = 1.5;
    double damage_onset_k = 900.0;
    double contents_contact_h = 550.0;
};

ShellSpec resolve_shell_spec(const std::string& shell_material, const std::string& geometry_kind,
                             const J& base_shell, double base_vent_pa) {
    ShellSpec s{};
    if (shell_material == "preset") {
        s.material_id = base_shell.value("material_id", "steel-can-prior");
        s.density_kg_m3 = base_shell.at("density_kg_m3").get<double>();
        s.specific_heat_j_kg_k = base_shell.at("specific_heat_j_kg_k").get<double>();
        const auto k = base_shell.at("conductivity_w_per_m_k").get<std::vector<double>>();
        s.conductivity_w_m_k = {k.at(0), k.at(1), k.at(2)};
        s.default_wall_mm = base_shell.at("thickness_m").get<double>() * 1000.0;
        s.default_vent_mpa = base_vent_pa * 1e-6;
        s.damage_onset_k = base_shell.value("damage_onset_k", 900.0);
        s.contents_contact_h = base_shell.value("contents_contact_h", 550.0);
        return s;
    }
    if (shell_material == "steel") {
        s.material_id = "datasheet-steel-can";
        s.density_kg_m3 = 7850.0;
        s.specific_heat_j_kg_k = 500.0;
        s.conductivity_w_m_k = {15.0, 15.0, 15.0};
        s.default_wall_mm = geometry_kind == "cylinder" ? 0.25 : 0.40;
        s.default_vent_mpa = 1.5;
        s.damage_onset_k = 900.0;
        s.contents_contact_h = 550.0;
        return s;
    }
    if (shell_material == "aluminum") {
        s.material_id = "datasheet-aluminum-can";
        s.density_kg_m3 = 2700.0;
        s.specific_heat_j_kg_k = 900.0;
        s.conductivity_w_m_k = {167.0, 167.0, 167.0};
        s.default_wall_mm = geometry_kind == "cylinder" ? 0.30 : 0.80;
        s.default_vent_mpa = 0.7;
        s.damage_onset_k = 750.0;
        s.contents_contact_h = 550.0;
        return s;
    }
    if (shell_material == "pouch_laminate") {
        s.material_id = "datasheet-pouch-laminate";
        s.density_kg_m3 = 1800.0;
        s.specific_heat_j_kg_k = 1100.0;
        s.conductivity_w_m_k = {2.0, 2.0, 2.0};
        s.default_wall_mm = 0.12;
        s.default_vent_mpa = 0.2;
        s.damage_onset_k = 420.0;
        s.contents_contact_h = 500.0;
        return s;
    }
    throw std::invalid_argument(
        "Unsupported datasheet shell_material '" + shell_material +
        "' (expected 'preset', 'steel', 'aluminum', or 'pouch_laminate')");
}

double geometry_volume_m3(const std::string& kind, const std::vector<double>& dims) {
    if (kind == "cylinder") {
        if (dims.size() != 2)
            throw std::invalid_argument("Cylinder geometry requires [radius_m, height_m]");
        return kPi * dims[0] * dims[0] * dims[1];
    }
    if (dims.size() != 3)
        throw std::invalid_argument("Prismatic/pouch geometry requires [x_m, y_m, z_m]");
    return dims[0] * dims[1] * dims[2];
}

double top_area_m2(const std::string& kind, const std::vector<double>& dims) {
    if (kind == "cylinder")
        return kPi * dims.at(0) * dims.at(0);
    return dims.at(0) * dims.at(1);
}

std::string fmt(double v, int prec = 2) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}

} // namespace

J build_battery_from_datasheet_with_summary(const J& base_preset, const J& datasheet) {
    if (!base_preset.is_object() || base_preset.value("format", "") != "battery-sim.battery" ||
        base_preset.value("version", 0) != 1)
        throw std::invalid_argument("Base preset must be a valid battery-sim.battery v1 JSON object");
    if (!datasheet.is_object())
        throw std::invalid_argument("Datasheet specification must be a JSON object");

    const auto& base_geom = base_preset.at("geometry");
    const std::string base_kind = base_geom.at("kind").get<std::string>();
    const auto base_inner_dims = base_geom.at("dimensions_m").get<std::vector<double>>();
    const double base_v_inner = geometry_volume_m3(base_kind, base_inner_dims);
    const double base_top_area = top_area_m2(base_kind, base_inner_dims);

    const auto& base_shell = base_preset.at("shell");
    const double base_wall_m = base_shell.at("thickness_m").get<double>();
    double base_vent_pa = 1500000.0;
    if (base_preset.contains("vents") && base_preset.at("vents").is_array() && !base_preset.at("vents").empty())
        base_vent_pa = base_preset.at("vents").at(0).at("channel").value("opening_pressure_pa", 1500000.0);

    const std::string kind = datasheet.value("geometry_kind", base_kind);
    if (kind != "cylinder" && kind != "prismatic" && kind != "pouch")
        throw std::invalid_argument("Datasheet geometry_kind must be 'cylinder', 'prismatic', or 'pouch'");

    const std::string shell_material = datasheet.value("shell_material", std::string("preset"));
    const ShellSpec shell_spec = resolve_shell_spec(shell_material, kind, base_shell, base_vent_pa);
    const double wall_mm =
        datasheet.contains("wall_thickness_mm") ? positive_number(datasheet, "wall_thickness_mm") : shell_spec.default_wall_mm;
    const double wall_m = wall_mm * 1e-3;

    // Resolve outer dimensions [mm] -> inner contents dimensions [m]
    std::vector<double> outer_mm;
    std::vector<double> inner_dims_m;
    double v_outer = 0.0;
    double v_inner = 0.0;
    double top_area = 0.0;
    double min_top_half_span = 0.0;

    if (kind == "cylinder") {
        double diameter_mm = 0.0;
        double height_mm = 0.0;
        if (datasheet.contains("outer_dimensions_mm")) {
            const auto& arr = datasheet.at("outer_dimensions_mm");
            if (!arr.is_array() || arr.size() != 2)
                throw std::invalid_argument("Cylinder outer_dimensions_mm must be [diameter_mm, height_mm]");
            diameter_mm = arr.at(0).get<double>();
            height_mm = arr.at(1).get<double>();
        } else if (datasheet.contains("diameter_mm") || datasheet.contains("height_mm")) {
            diameter_mm = positive_number(datasheet, "diameter_mm");
            height_mm = positive_number(datasheet, "height_mm");
        } else if (base_kind == "cylinder") {
            diameter_mm = 2.0 * (base_inner_dims.at(0) + base_wall_m) * 1000.0;
            height_mm = (base_inner_dims.at(1) + 2.0 * base_wall_m) * 1000.0;
        } else {
            throw std::invalid_argument(
                "Cylinder datasheet requires diameter_mm & height_mm (or outer_dimensions_mm: [D, H])");
        }
        if (!std::isfinite(diameter_mm) || diameter_mm <= 0.0 || !std::isfinite(height_mm) || height_mm <= 0.0)
            throw std::invalid_argument("Cylinder diameter_mm and height_mm must be finite and positive");
        const double r_outer = 0.5 * diameter_mm * 1e-3;
        const double h_outer = height_mm * 1e-3;
        const double r_inner = r_outer - wall_m;
        const double h_inner = h_outer - 2.0 * wall_m;
        if (!(r_inner > 1e-4 && h_inner > 1e-4))
            throw std::invalid_argument("Shell wall_thickness_mm leaves no positive internal cylinder volume");
        outer_mm = {diameter_mm, height_mm};
        inner_dims_m = {r_inner, h_inner};
        v_outer = kPi * r_outer * r_outer * h_outer;
        v_inner = kPi * r_inner * r_inner * h_inner;
        top_area = kPi * r_inner * r_inner;
        min_top_half_span = r_inner;
    } else {
        double x_mm = 0.0, y_mm = 0.0, z_mm = 0.0;
        if (datasheet.contains("outer_dimensions_mm")) {
            const auto& arr = datasheet.at("outer_dimensions_mm");
            if (!arr.is_array() || arr.size() != 3)
                throw std::invalid_argument(
                    "Prismatic/pouch outer_dimensions_mm must be [thickness_x_mm, width_y_mm, height_z_mm]");
            x_mm = arr.at(0).get<double>();
            y_mm = arr.at(1).get<double>();
            z_mm = arr.at(2).get<double>();
        } else if (datasheet.contains("thickness_mm") || datasheet.contains("width_x_mm") ||
                   datasheet.contains("width_mm") || datasheet.contains("length_y_mm") ||
                   datasheet.contains("height_mm") || datasheet.contains("height_z_mm")) {
            x_mm = datasheet.contains("thickness_mm") ? positive_number(datasheet, "thickness_mm")
                                                      : positive_number(datasheet, "width_x_mm");
            y_mm = datasheet.contains("width_mm") ? positive_number(datasheet, "width_mm")
                                                  : positive_number(datasheet, "length_y_mm");
            z_mm = datasheet.contains("height_mm") ? positive_number(datasheet, "height_mm")
                                                   : positive_number(datasheet, "height_z_mm");
        } else if (base_kind != "cylinder") {
            x_mm = (base_inner_dims.at(0) + 2.0 * base_wall_m) * 1000.0;
            y_mm = (base_inner_dims.at(1) + 2.0 * base_wall_m) * 1000.0;
            z_mm = (base_inner_dims.at(2) + 2.0 * base_wall_m) * 1000.0;
        } else {
            throw std::invalid_argument(
                "Prismatic/pouch datasheet requires thickness_mm, width_mm, height_mm (or outer_dimensions_mm: [X, Y, Z])");
        }
        if (!std::isfinite(x_mm) || x_mm <= 0.0 || !std::isfinite(y_mm) || y_mm <= 0.0 || !std::isfinite(z_mm) ||
            z_mm <= 0.0)
            throw std::invalid_argument("Prismatic/pouch outer dimensions must be finite and positive");
        const double ox = x_mm * 1e-3, oy = y_mm * 1e-3, oz = z_mm * 1e-3;
        const double ix = ox - 2.0 * wall_m, iy = oy - 2.0 * wall_m, iz = oz - 2.0 * wall_m;
        if (!(ix > 1e-4 && iy > 1e-4 && iz > 1e-4))
            throw std::invalid_argument("Shell wall_thickness_mm leaves no positive internal cell volume");
        outer_mm = {x_mm, y_mm, z_mm};
        inner_dims_m = {ix, iy, iz};
        v_outer = ox * oy * oz;
        v_inner = ix * iy * iz;
        top_area = ix * iy;
        min_top_half_span = 0.5 * std::min(ix, iy);
    }

    const double vol_ratio = v_inner / base_v_inner;
    const double v_shell = std::max(0.0, v_outer - v_inner);
    const double m_shell_kg = shell_spec.density_kg_m3 * v_shell;
    const double c_shell_j_k = m_shell_kg * shell_spec.specific_heat_j_kg_k;

    const auto& base_contents = base_preset.at("contents");
    const auto& base_conv = base_contents.at("conversion");
    const auto& base_thermal = base_contents.at("thermal");
    const auto& base_elec = base_contents.at("electrical");

    const double base_mass_kg = base_conv.at("mass_kg").get<double>();
    const bool has_volatile = base_conv.contains("volatile_phase") && base_conv.at("volatile_phase").is_object();
    const double base_liq_kg = has_volatile ? base_conv.at("volatile_phase").at("initial_mass_kg").get<double>() : 0.0;
    const double liq_cp = has_volatile ? base_conv.at("volatile_phase").value("liquid_cp", 1800.0) : 1800.0;
    const double liq_rho = has_volatile ? base_conv.at("volatile_phase").value("density_kg_m3", 1200.0) : 1200.0;
    const double reactant_cp = base_conv.value("reactant_cp", 900.0);
    const double r_vol = (base_mass_kg > 0.0 && base_liq_kg > 0.0) ? std::clamp(base_liq_kg / base_mass_kg, 0.02, 0.25) : 0.0;

    // Resolve contents mass, reactive inventory, volatile inventory, and heat capacity
    double m_contents_kg = 0.0;
    double m_active_kg = 0.0;
    double m_liq_kg = 0.0;
    double c_contents_j_k = 0.0;
    const bool has_mass_g = datasheet.contains("mass_g");
    if (has_mass_g) {
        const double m_cell_kg = positive_number(datasheet, "mass_g") * 1e-3;
        if (m_cell_kg <= m_shell_kg * 1.05)
            throw std::invalid_argument("Datasheet mass_g (" + fmt(m_cell_kg * 1000.0, 1) +
                                        " g) must exceed computed shell mass (" + fmt(m_shell_kg * 1000.0, 1) + " g)");
        m_contents_kg = m_cell_kg - m_shell_kg;
        const double cp_contents = datasheet.contains("specific_heat_j_kg_k")
                                       ? positive_number(datasheet, "specific_heat_j_kg_k")
                                       : kDefaultContentsCpJKgK;
        c_contents_j_k = m_contents_kg * cp_contents;

        // Physical jellyroll split: ~65% reactive electrode mass (anode+cathode active coatings),
        // ~r_vol*65% liquid electrolyte (~8-12%), and ~23-27% inert Cu/Al foils, tabs, CID, and separator.
        // Cap so inert heat capacity stays strictly positive.
        const double rho_contents = m_contents_kg / v_inner;
        if (rho_contents > 3500.0) {
            throw std::invalid_argument(
                "Datasheet mass_g (" + fmt(m_cell_kg * 1000.0, 1) +
                " g) implies an unphysical jellyroll density (" + fmt(rho_contents, 0) +
                " kg/m^3 > 3500 kg/m^3) for the given outer dimensions.");
        }
        const double max_f_for_cp = (0.88 * cp_contents) / (reactant_cp + r_vol * liq_cp);
        const double f_active = std::min(0.65, max_f_for_cp);
        if (!(f_active > 0.1))
            throw std::invalid_argument("specific_heat_j_kg_k is too low to satisfy positive inert heat capacity");
        m_active_kg = m_contents_kg * f_active;
        m_liq_kg = m_active_kg * r_vol;
    } else {
        m_active_kg = base_mass_kg * vol_ratio;
        m_liq_kg = base_liq_kg * vol_ratio;
        m_contents_kg = m_active_kg / 0.65;
        if (datasheet.contains("specific_heat_j_kg_k")) {
            c_contents_j_k = m_contents_kg * positive_number(datasheet, "specific_heat_j_kg_k");
        } else {
            c_contents_j_k = base_thermal.at("heat_capacity_j_per_k").get<double>() * vol_ratio;
        }
        const double min_required_c = 1.05 * (m_active_kg * reactant_cp + m_liq_kg * liq_cp);
        if (c_contents_j_k < min_required_c)
            c_contents_j_k = min_required_c;
    }

    const double occupied_v =
        m_active_kg / kReactantDensityKgM3 + (m_liq_kg > 0.0 ? m_liq_kg / liq_rho : 0.0);
    const double pore_fraction = (v_inner - occupied_v) / v_inner;
    if (!(pore_fraction > 0.02)) {
        throw std::invalid_argument(
            "Cell mass (" + fmt((m_contents_kg + m_shell_kg) * 1000.0, 1) +
            " g) is too dense for the given outer dimensions and wall thickness (free pore fraction = " +
            fmt(pore_fraction * 100.0, 1) + "%, must be > 2%). Check dimensions/mass.");
    }

    // Resolve electrical capacity [Ah], nominal voltage [V], and electrical energy [J]
    const double base_q_coul = base_elec.value("nominal_capacity_coulomb", 0.0);
    const double base_q_ah = base_q_coul > 0.0 ? base_q_coul / 3600.0 : 0.0;
    const double base_e_elec_j = base_conv.value("full_charge_energy_j", -1.0);
    const double base_u_nom = (base_q_coul > 0.0 && base_e_elec_j > 0.0) ? (base_e_elec_j / base_q_coul) : 3.3;

    double capacity_ah = 0.0;
    if (datasheet.contains("capacity_ah")) {
        capacity_ah = positive_number(datasheet, "capacity_ah");
    } else if (base_q_ah > 0.0) {
        capacity_ah = base_q_ah * vol_ratio;
    } else {
        throw std::invalid_argument("Datasheet capacity_ah is required when base preset has no nominal capacity");
    }
    const double nominal_voltage_v =
        datasheet.contains("nominal_voltage_v") ? positive_number(datasheet, "nominal_voltage_v") : base_u_nom;
    const double q_coul = capacity_ah * 3600.0;
    const double full_charge_energy_j = q_coul * nominal_voltage_v;

    // Resolve internal resistance [Ohm] (DCIR vs ACIR 1 kHz)
    const double base_r_ohm = base_elec.at("resistance_ohm").get<double>();
    const double alpha = base_elec.value("polarization_resistance_fraction", 0.0);
    const std::string r_kind = datasheet.value("resistance_kind", std::string("dcir"));
    if (r_kind != "dcir" && r_kind != "acir_1khz")
        throw std::invalid_argument("Datasheet resistance_kind must be 'dcir' or 'acir_1khz'");

    double r_tot_ohm = base_r_ohm;
    if (datasheet.contains("resistance_mohm")) {
        const double r_in_ohm = positive_number(datasheet, "resistance_mohm") * 1e-3;
        if (r_kind == "acir_1khz") {
            const double ohmic_share = std::max(0.05, 1.0 - alpha);
            r_tot_ohm = r_in_ohm / ohmic_share;
        } else {
            r_tot_ohm = r_in_ohm;
        }
    } else if (base_q_ah > 0.0) {
        r_tot_ohm = base_r_ohm * (base_q_ah / capacity_ah);
    } else {
        r_tot_ohm = base_r_ohm / vol_ratio;
    }
    const double r_scale = base_r_ohm > 0.0 ? (r_tot_ohm / base_r_ohm) : 1.0;

    // Assemble derived battery-sim.battery v1 contract
    J model = base_preset;
    const std::string base_id = base_preset.at("id").get<std::string>();
    const std::string base_rev = base_preset.at("revision").get<std::string>();
    const std::string custom_id =
        sanitize_id(datasheet.value("id", base_id + "-datasheet"), base_id + "-datasheet");
    const std::string custom_rev = sanitize_id(datasheet.value("revision", std::string("datasheet-v1")), "datasheet-v1");
    const std::string label = datasheet.value("label", custom_id);

    model["id"] = custom_id;
    model["revision"] = custom_rev;
    model["geometry"] = {{"kind", kind}, {"dimensions_m", inner_dims_m}};

    model["contents"]["thermal"]["heat_capacity_j_per_k"] = c_contents_j_k;
    model["contents"]["conversion"]["mass_kg"] = m_active_kg;
    model["contents"]["conversion"]["full_charge_energy_j"] = full_charge_energy_j;
    if (has_volatile)
        model["contents"]["conversion"]["volatile_phase"]["initial_mass_kg"] = m_liq_kg;

    auto& elec = model["contents"]["electrical"];
    elec["nominal_capacity_coulomb"] = q_coul;
    elec["resistance_ohm"] = r_tot_ohm;
    if (elec.contains("min_resistance_ohm")) {
        const double min_r = std::min(r_tot_ohm * 0.5, elec.at("min_resistance_ohm").get<double>() * r_scale);
        elec["min_resistance_ohm"] = std::max(1e-6, min_r);
    }
    if (elec.contains("max_resistance_ohm")) {
        const double max_r = std::max(r_tot_ohm * 2.0, elec.at("max_resistance_ohm").get<double>() * r_scale);
        elec["max_resistance_ohm"] = max_r;
    }

    auto& shell = model["shell"];
    shell["material_id"] = shell_spec.material_id;
    shell["thickness_m"] = wall_m;
    shell["density_kg_m3"] = shell_spec.density_kg_m3;
    shell["specific_heat_j_kg_k"] = shell_spec.specific_heat_j_kg_k;
    shell["conductivity_w_per_m_k"] = {
        shell_spec.conductivity_w_m_k[0], shell_spec.conductivity_w_m_k[1], shell_spec.conductivity_w_m_k[2]};
    shell["contents_contact_h"] = shell_spec.contents_contact_h;
    shell["damage_onset_k"] = shell_spec.damage_onset_k;
    if (shell.contains("face_materials") && shell.at("face_materials").is_object()) {
        for (auto& [face_key, fm] : shell["face_materials"].items()) {
            if (!fm.is_object())
                continue;
            fm["conductivity_w_per_m_k"] = {
                shell_spec.conductivity_w_m_k[0], shell_spec.conductivity_w_m_k[1], shell_spec.conductivity_w_m_k[2]};
            if (shell_material != "preset") {
                fm["material_id"] = shell_spec.material_id + "-" + face_key;
                if (face_key == "-z")
                    fm["damage_onset_k"] = shell_spec.damage_onset_k;
            }
        }
    }

    const bool has_vent_mpa = datasheet.contains("vent_pressure_mpa");
    const double vent_mpa = has_vent_mpa ? positive_number(datasheet, "vent_pressure_mpa") : shell_spec.default_vent_mpa;
    if (model.contains("vents") && model.at("vents").is_array()) {
        const double linear_top_scale = std::sqrt(top_area / std::max(1e-12, base_top_area));
        for (auto& vent : model["vents"]) {
            auto& ch = vent.at("channel");
            ch["area_m2"] = top_area;
            if (has_vent_mpa || shell_material != "preset")
                ch["opening_pressure_pa"] = vent_mpa * 1e6;
            if (ch.contains("damage_opening") && ch.at("damage_opening").is_object() &&
                ch.at("damage_opening").contains("valve") && ch.at("damage_opening").at("valve").is_object()) {
                auto& valve = ch["damage_opening"]["valve"];
                const double base_vr = valve.value("radius_m", 0.0015);
                // Keep centred valve strictly inside the centre thermal patch of a 3x3 face (half-width = span/6).
                const double max_vr = std::max(0.0001, 0.28 * min_top_half_span);
                const double scaled_vr = std::clamp(base_vr * linear_top_scale, 0.0001, max_vr);
                valve["radius_m"] = scaled_vr;
                valve["center_m"] = {0.0, 0.0};
            }
        }
    }

    // Honest provenance: derived cell combines calibrated intensive chemistry with client datasheet specs
    model["provenance"]["status"] = "mixed";
    model["provenance"]["notes"] =
        "Datasheet-derived cell '" + label + "' built from calibrated donor '" + base_id + "/" + base_rev +
        "': " + kind + ", Q_nom=" + fmt(capacity_ah, 3) + " Ah, U_nom=" + fmt(nominal_voltage_v, 3) +
        " V (E_elec=" + fmt(full_charge_energy_j * 1e-3, 2) + " kJ), m_cell=" +
        fmt((m_contents_kg + m_shell_kg) * 1000.0, 1) + " g (shell " + fmt(m_shell_kg * 1000.0, 1) +
        " g, contents " + fmt(m_contents_kg * 1000.0, 1) + " g, C_contents=" + fmt(c_contents_j_k, 1) +
        " J/K), R_DC=" + fmt(r_tot_ohm * 1000.0, 2) + " mOhm (R0=" + fmt(r_tot_ohm * (1.0 - alpha) * 1000.0, 2) +
        " mOhm), P_vent=" + fmt(vent_mpa, 2) + " MPa.";
    if (!model["provenance"].contains("sources") || !model["provenance"]["sources"].is_array())
        model["provenance"]["sources"] = J::array();
    model["provenance"]["sources"].push_back("datasheet:" + custom_id);

    const double net_heat_j_kg = base_conv.value("net_heat_j_per_kg", 0.0);
    const double precursor_yield = base_conv.value("precursor_yield", 1.0);
    const J derived = {
        {"donor_id", base_id},
        {"donor_revision", base_rev},
        {"geometry_kind", kind},
        {"outer_dimensions_mm", outer_mm},
        {"inner_dimensions_m", inner_dims_m},
        {"wall_thickness_mm", wall_mm},
        {"shell_material", shell_material},
        {"internal_volume_l", v_inner * 1000.0},
        {"total_mass_g", (m_contents_kg + m_shell_kg) * 1000.0},
        {"shell_mass_g", m_shell_kg * 1000.0},
        {"contents_mass_g", m_contents_kg * 1000.0},
        {"active_mass_g", m_active_kg * 1000.0},
        {"volatile_mass_g", m_liq_kg * 1000.0},
        {"heat_capacity_j_per_k", c_contents_j_k},
        {"shell_heat_capacity_j_per_k", c_shell_j_k},
        {"capacity_ah", capacity_ah},
        {"nominal_voltage_v", nominal_voltage_v},
        {"electrical_energy_kj", full_charge_energy_j * 1e-3},
        {"chemical_energy_kj", m_active_kg * net_heat_j_kg * precursor_yield * 1e-3},
        {"resistance_dc_mohm", r_tot_ohm * 1000.0},
        {"resistance_r0_mohm", r_tot_ohm * (1.0 - alpha) * 1000.0},
        {"pore_volume_fraction", pore_fraction},
        {"vent_pressure_mpa", vent_mpa},
        {"vent_area_cm2", top_area * 1e4},
    };
    return J{{"model", std::move(model)}, {"derived", derived}};
}

J build_battery_from_datasheet(const J& base_preset, const J& datasheet) {
    return build_battery_from_datasheet_with_summary(base_preset, datasheet).at("model");
}

J apply_battery_datasheet(const J& experiment, const J& base_preset, const J& datasheet, std::size_t model_index,
                          const std::string& battery_id) {
    const J custom_model = build_battery_from_datasheet(base_preset, datasheet);
    return apply_battery_model_preset(experiment, custom_model, model_index, battery_id);
}

} // namespace battery
