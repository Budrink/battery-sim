#include "battery_job/job.hpp"
#include "artifacts.hpp"
#include "battery_native/contracts/datasheet_builder.hpp"
#include "battery_native/contracts/enclosure_openings.hpp"
#include "battery_native/contracts/experiment_contract.hpp"
#include "battery_native/contracts/experiment_editing.hpp"
#include "battery_native/geometry/control_volume_geometry.hpp"
#include "battery_native/scenario_document.hpp"
#include "battery_native/thermal/state_geometry.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace battery::job {
namespace {
using nlohmann::json;

std::filesystem::path locate_catalog_dir() {
    if (const char* env = std::getenv("TUNGAR_CATALOG_DIR"); env && *env) {
        std::filesystem::path p(env);
        if (std::filesystem::exists(p / "catalog.json"))
            return p;
    }
    for (const char* candidate : {
             "/usr/local/share/tungar/catalog",
             "examples/contracts/batteries",
             "../examples/contracts/batteries",
             "../../examples/contracts/batteries",
         }) {
        std::filesystem::path p(candidate);
        if (std::filesystem::exists(p / "catalog.json"))
            return p;
    }
    throw std::runtime_error("Calibrated battery catalog directory not found");
}

std::filesystem::path locate_starter_experiment() {
    if (const char* env = std::getenv("TUNGAR_STARTER_EXPERIMENT"); env && *env) {
        std::filesystem::path p(env);
        if (std::filesystem::is_regular_file(p))
            return p;
    }
    for (const char* candidate : {
             "/usr/local/share/tungar/starter/laboratory-starter.json",
             "examples/contracts/laboratory-current.json",
             "../examples/contracts/laboratory-current.json",
             "../../examples/contracts/laboratory-current.json",
         }) {
        std::filesystem::path p(candidate);
        if (std::filesystem::is_regular_file(p))
            return p;
    }
    throw std::runtime_error("Starter experiment template not found");
}

json load_preset_by_id(const std::filesystem::path& catalog_dir, const std::string& model_id) {
    const json catalog = read_json(catalog_dir / "catalog.json", 4u << 20);
    if (!catalog.contains("models") || !catalog.at("models").is_array())
        throw std::runtime_error("Catalog index missing models array");
    for (const auto& entry : catalog.at("models")) {
        if (entry.value("id", "") == model_id) {
            const std::string rel = entry.value("path", "");
            std::filesystem::path file = catalog_dir / std::filesystem::path(rel).filename();
            if (!std::filesystem::is_regular_file(file))
                throw std::runtime_error("Catalog preset file missing: " + file.string());
            return read_json(file, 4u << 20);
        }
    }
    throw std::invalid_argument("Unknown cell_model_id in catalog: " + model_id);
}

std::array<double, 3> cell_footprint_m(const json& preset) {
    const auto& geom = preset.at("geometry");
    const std::string kind = geom.at("kind").get<std::string>();
    const auto dims = geom.at("dimensions_m").get<std::vector<double>>();
    const double wall = preset.contains("shell") && preset.at("shell").is_object()
                            ? std::max(0.0, preset.at("shell").value("thickness_m", 0.0))
                            : 0.0;
    if (kind == "cylinder" && dims.size() >= 2) {
        const double d = 2.0 * (dims[0] + wall);
        return {d, d, dims[1] + 2.0 * wall};
    }
    if (dims.size() >= 3) {
        return {dims[0] + 2.0 * wall, dims[1] + 2.0 * wall, dims[2] + 2.0 * wall};
    }
    return {0.018, 0.018, 0.065};
}

struct PadThermalSpec {
    double thickness_m = 0.0; // 0 = auto from gap
    double conductivity_w_per_m_k = 0.06;
    double density_kg_m3 = 1900.0;
    double specific_heat_j_kg_k = 880.0;
};

PadThermalSpec parse_pad_spec(const json& layout, const char* key, const std::string& pad_kind) {
    PadThermalSpec s;
    const bool is_ins = (pad_kind == "insulation");
    s.conductivity_w_per_m_k = is_ins ? 0.06 : 160.0;
    s.density_kg_m3 = is_ins ? 1900.0 : 2700.0;
    s.specific_heat_j_kg_k = is_ins ? 880.0 : 900.0;
    if (layout.contains(key) && layout.at(key).is_object()) {
        const auto& o = layout.at(key);
        if (o.contains("thickness_mm") && o.at("thickness_mm").is_number())
            s.thickness_m = std::clamp(o.at("thickness_mm").get<double>(), 0.5, 30.0) * 1e-3;
        if (o.contains("conductivity_w_per_m_k") && o.at("conductivity_w_per_m_k").is_number())
            s.conductivity_w_per_m_k = std::clamp(o.at("conductivity_w_per_m_k").get<double>(), 0.005, 500.0);
        if (o.contains("density_kg_m3") && o.at("density_kg_m3").is_number())
            s.density_kg_m3 = std::clamp(o.at("density_kg_m3").get<double>(), 20.0, 20000.0);
        if (o.contains("specific_heat_j_kg_k") && o.at("specific_heat_j_kg_k").is_number())
            s.specific_heat_j_kg_k = std::clamp(o.at("specific_heat_j_kg_k").get<double>(), 100.0, 5000.0);
    }
    return s;
}

struct LayoutResult {
    std::vector<std::array<double, 3>> positions;
    std::vector<double> z_centers;
    std::vector<double> col_x;
    std::string kind = "grid";
    std::string inter_layer_pad = "none";
    std::string inter_column_pad = "none";
    PadThermalSpec inter_layer_spec;
    PadThermalSpec inter_column_spec;
    int cols = 1;
    int rows = 1;
    int layers = 1;
    double xy_gap_m = 0.0;
    double gap_x_m = 0.0;
    double gap_y_m = 0.0;
    double layer_gap_m = 0.0;
};

LayoutResult compute_layout(const json& layout, const std::array<double, 3>& footprint) {
    LayoutResult res;
    res.kind = layout.value("kind", "grid");
    res.inter_layer_pad = layout.value("inter_layer_pad", std::string("none"));
    res.inter_column_pad = layout.value("inter_column_pad", std::string("none"));
    res.inter_layer_spec = parse_pad_spec(layout, "inter_layer_pad_spec", res.inter_layer_pad);
    res.inter_column_spec = parse_pad_spec(layout, "inter_column_pad_spec", res.inter_column_pad);
    res.layers = std::clamp(layout.value("layers", 1), 1, 8);
    const double base_gap_mm = std::max(0.0, layout.value("gap_mm", 0.5));
    double gap_x_m = std::max(0.0, layout.value("gap_x_mm", base_gap_mm)) * 1e-3;
    double gap_y_m = std::max(0.0, layout.value("gap_y_mm", base_gap_mm)) * 1e-3;
    double layer_gap_m = std::clamp(layout.value("layer_gap_mm", 4.0), 0.0, 50.0) * 1e-3;

    if (res.layers > 1 && layer_gap_m < 1.5e-3)
        layer_gap_m = 1.5e-3;
    if (res.layers > 1 && res.inter_layer_pad != "none") {
        const double min_gap =
            res.inter_layer_spec.thickness_m > 0.0 ? (res.inter_layer_spec.thickness_m + 1.5e-3) : 3.0e-3;
        layer_gap_m = std::max(layer_gap_m, min_gap);
    }
    if (res.kind == "grid" && res.inter_column_pad != "none") {
        const double min_gap =
            res.inter_column_spec.thickness_m > 0.0 ? (res.inter_column_spec.thickness_m + 0.8e-3) : 2.5e-3;
        gap_x_m = std::max(gap_x_m, min_gap);
    }
    res.gap_x_m = gap_x_m;
    res.gap_y_m = gap_y_m;
    res.xy_gap_m = gap_x_m;
    res.layer_gap_m = layer_gap_m;

    std::vector<std::array<double, 3>> base_xy;
    if (res.kind == "custom" && layout.contains("positions_mm") && layout.at("positions_mm").is_array()) {
        for (const auto& p : layout.at("positions_mm")) {
            if (!p.is_array() || p.size() < 2)
                throw std::invalid_argument("custom layout positions_mm entries must be [x, y] or [x, y, z]");
            base_xy.push_back({p[0].get<double>() * 1e-3,
                               p[1].get<double>() * 1e-3,
                               p.size() >= 3 ? p[2].get<double>() * 1e-3 : 0.0});
        }
    } else if (res.kind == "hex") {
        std::vector<int> rows_per_col;
        if (layout.contains("rows_per_column") && layout.at("rows_per_column").is_array() &&
            !layout.at("rows_per_column").empty()) {
            for (const auto& v : layout.at("rows_per_column"))
                rows_per_col.push_back(std::clamp(v.get<int>(), 1, 32));
        } else {
            const int cols = std::clamp(layout.value("columns", 4), 1, 32);
            const int rows = std::clamp(layout.value("rows", 4), 1, 32);
            rows_per_col.assign(static_cast<std::size_t>(cols), rows);
        }
        res.cols = static_cast<int>(rows_per_col.size());
        res.rows = rows_per_col.empty() ? 1 : *std::max_element(rows_per_col.begin(), rows_per_col.end());
        const double pitch_y = layout.contains("pitch_y_mm")
                                   ? layout.at("pitch_y_mm").get<double>() * 1e-3
                                   : (footprint[1] + gap_y_m);
        const double pitch_x = layout.contains("pitch_x_mm")
                                   ? layout.at("pitch_x_mm").get<double>() * 1e-3
                                   : ((footprint[0] + gap_x_m) * 0.8660254037844386);
        const double x_center = 0.5 * static_cast<double>(rows_per_col.size() - 1) * pitch_x;
        double min_y = 1e9, max_y = -1e9;
        for (std::size_t col = 0; col < rows_per_col.size(); ++col) {
            const int n = rows_per_col[col];
            const double x = static_cast<double>(col) * pitch_x - x_center;
            const double stagger = (col % 2 == 1) ? (0.5 * pitch_y) : 0.0;
            for (int r = 0; r < n; ++r) {
                const double y = static_cast<double>(r) * pitch_y + stagger;
                min_y = std::min(min_y, y);
                max_y = std::max(max_y, y);
                base_xy.push_back({x, y, 0.0});
            }
        }
        const double y_mid = 0.5 * (min_y + max_y);
        for (auto& p : base_xy)
            p[1] -= y_mid;
    } else {
        const int cols = std::clamp(layout.value("columns", 2), 1, 32);
        const int rows = std::clamp(layout.value("rows", 2), 1, 32);
        res.cols = cols;
        res.rows = rows;
        const double pitch_x = layout.contains("pitch_x_mm")
                                   ? layout.at("pitch_x_mm").get<double>() * 1e-3
                                   : (footprint[0] + gap_x_m);
        const double pitch_y = layout.contains("pitch_y_mm")
                                   ? layout.at("pitch_y_mm").get<double>() * 1e-3
                                   : (footprint[1] + gap_y_m);
        const double x_center = 0.5 * static_cast<double>(cols - 1) * pitch_x;
        const double y_center = 0.5 * static_cast<double>(rows - 1) * pitch_y;
        res.col_x.reserve(static_cast<std::size_t>(cols));
        for (int c = 0; c < cols; ++c) {
            const double xc = static_cast<double>(c) * pitch_x - x_center;
            res.col_x.push_back(xc);
            for (int r = 0; r < rows; ++r) {
                base_xy.push_back({xc, static_cast<double>(r) * pitch_y - y_center, 0.0});
            }
        }
    }

    const double pitch_z = footprint[2] + layer_gap_m;
    const double z_center = 0.5 * static_cast<double>(res.layers - 1) * pitch_z;
    for (int l = 0; l < res.layers; ++l) {
        const double zl = (res.layers == 1) ? 0.0 : (static_cast<double>(l) * pitch_z - z_center);
        res.z_centers.push_back(zl);
        for (const auto& p : base_xy)
            res.positions.push_back({p[0], p[1], p[2] + zl});
    }

    if (res.positions.empty() || res.positions.size() > 128)
        throw std::invalid_argument("Pack must contain between 1 and 128 battery cells");
    return res;
}

json build_enclosure_properties(const json& enc, const std::array<double, 3>& inside_size,
                                const std::array<double, 3>& center, double initial_temp_k) {
    const std::string mat = enc.value("material", "ABS");
    const double thickness_m = std::clamp(enc.value("wall_thickness_mm", 4.5), 0.5, 25.0) * 1e-3;
    const double gas_h = std::clamp(enc.value("gas_contact_h_w_m2_k", 15.0), 1.0, 5000.0);
    const double amb_h = std::clamp(enc.value("ambient_h_w_m2_k", 10.0), 0.0, 5000.0);
    const double gas_cell_m = std::clamp(enc.value("gas_cell_size_mm", 20.0), 8.0, 60.0) * 1e-3;

    double rho = 1050.0, cp = 1400.0, k = 0.2;
    double dmg_onset = 420.0, dmg_rate = 0.01, dmg_scale = 30.0;
    std::string mat_id = "ABS";
    if (mat == "aluminum") {
        mat_id = "aluminum";
        rho = 2700.0; cp = 900.0; k = 167.0;
        dmg_onset = 900.0; dmg_rate = 0.0; dmg_scale = 50.0;
    } else if (mat == "steel") {
        mat_id = "steel";
        rho = 7850.0; cp = 490.0; k = 45.0;
        dmg_onset = 1400.0; dmg_rate = 0.0; dmg_scale = 80.0;
    }

    return {
        {"material_id", mat_id},
        {"inside_dimensions_m", {inside_size[0], inside_size[1], inside_size[2]}},
        {"position_m", {center[0], center[1], center[2]}},
        {"thickness_m", thickness_m},
        {"density_kg_m3", rho},
        {"specific_heat_j_kg_k", cp},
        {"conductivity_w_per_m_k", {k, k, k}},
        {"gas_contact_h_w_m2_k", gas_h},
        {"ambient_h_w_m2_k", amb_h},
        {"initial_temperature_k", initial_temp_k},
        {"ambient_temperature_k", initial_temp_k},
        {"damage_onset_k", dmg_onset},
        {"damage_rate_per_s", dmg_rate},
        {"damage_scale_k", dmg_scale},
        {"gas_cell_size_m", gas_cell_m},
        {"solid_contact_h_w_m2_k", enc.value("solid_contact_h_w_m2_k", 15.0)},
        {"gas_discharge_coefficient", 0.7},
    };
}
} // namespace

int build_pack(const std::filesystem::path& pack_path, std::ostream& out) {
    try {
        const json spec = read_json(pack_path, 4u << 20);
        const std::string model_id = spec.at("cell_model_id").get<std::string>();
        const auto catalog_dir = locate_catalog_dir();
        json preset = load_preset_by_id(catalog_dir, model_id);
        json derived_cell;
        if (spec.contains("cell_datasheet") && spec.at("cell_datasheet").is_object() &&
            !spec.at("cell_datasheet").empty()) {
            const json ds_res = build_battery_from_datasheet_with_summary(preset, spec.at("cell_datasheet"));
            preset = ds_res.at("model");
            derived_cell = ds_res.at("derived");
        }
        const auto footprint = cell_footprint_m(preset);
        const auto layout_res = compute_layout(spec.value("layout", json::object()), footprint);
        const auto& positions = layout_res.positions;

        const double initial_soc = std::clamp(spec.value("initial_soc", 1.0), 0.0, 1.0);
        const double initial_temp_k = std::clamp(spec.value("initial_temperature_c", 25.0), -20.0, 120.0) + 273.15;

        json e = prepare_new_laboratory(read_json(locate_starter_experiment(), 4u << 20));
        e["name"] = spec.value("name", "Custom Pack (" + model_id + ")");
        if (e.contains("assembly"))
            e["assembly"]["electrical_circuit"] = {
                {"mode", "unmapped_drives"}, {"nodes", json::array()}, {"branches", json::array()}};
        if (e.contains("conditions") && e["conditions"].contains("source_drives"))
            e["conditions"]["source_drives"] = json::array();

        const std::string geom_kind =
            preset.contains("geometry") && preset.at("geometry").is_object()
                ? preset.at("geometry").value("kind", "cylinder")
                : "cylinder";
        const double clamping_pressure_kpa =
            std::clamp(spec.value("layout", json::object()).value("clamping_pressure_kpa", 0.0), 0.0, 2000.0);
        const bool is_clamped_flat =
            clamping_pressure_kpa > 0.0 && (geom_kind == "pouch" || geom_kind == "prismatic") &&
            layout_res.xy_gap_m <= 0.55e-3;

        // Under mechanical stack clamping, the laminate foil / casing stays pressed against the
        // electrode stack (matching the directed_geometry clamping conductance) and thin pouches
        // do not delaminate into an insulating air gap when softened above damage_onset_k.
        if (is_clamped_flat && preset.contains("shell") && preset.at("shell").is_object()) {
            auto& sh = preset["shell"];
            const double h_clamp = clamped_contact_h_w_m2_k(clamping_pressure_kpa);
            sh["contents_contact_h"] = std::max(sh.value("contents_contact_h", 700.0), h_clamp);
            if (geom_kind == "pouch") {
                const double orig_dcf = sh.value("destroyed_conductance_factor", 0.25);
                const double clamp_frac = std::clamp(clamping_pressure_kpa / 150.0, 0.0, 1.0);
                sh["destroyed_conductance_factor"] = std::max(orig_dcf, orig_dcf + (1.0 - orig_dcf) * clamp_frac);
            }
        }

        e = apply_battery_model_preset(e, preset, 0, "");

        // Temporarily park cell 0 far from pack bounds so duplicate_battery's default +40mm
        // spawn offset never collides with already-placed cells, then restore cell 0 at positions[0].
        const std::string first_id = e.at("assembly").at("batteries").at(0).at("id").get<std::string>();
        e["assembly"]["batteries"][0]["pose"]["position_m"] = {10.0, 0.0, 0.0};

        // Duplicate and place remaining cells
        for (std::size_t i = 1; i < positions.size(); ++i) {
            e = duplicate_battery(e, first_id);
            auto& b = e["assembly"]["batteries"].back();
            b["pose"]["position_m"] = {positions[i][0], positions[i][1], positions[i][2]};
        }
        e["assembly"]["batteries"][0]["pose"]["position_m"] = {positions[0][0], positions[0][1], positions[0][2]};

        std::vector<std::string> battery_ids;
        std::array<double, 2> xy_lo{1e9, 1e9}, xy_hi{-1e9, -1e9};
        for (std::size_t i = 0; i < e["assembly"]["batteries"].size(); ++i) {
            auto& b = e["assembly"]["batteries"][i];
            battery_ids.push_back(b.at("id").get<std::string>());
            b["initial_state"]["charged_fraction"] = initial_soc;
            b["initial_state"]["temperature_k"] = initial_temp_k;
            b["initial_state"]["shell_temperature_k"] = initial_temp_k;
            xy_lo[0] = std::min(xy_lo[0], positions[i][0] - 0.5 * footprint[0]);
            xy_hi[0] = std::max(xy_hi[0], positions[i][0] + 0.5 * footprint[0]);
            xy_lo[1] = std::min(xy_lo[1], positions[i][1] - 0.5 * footprint[1]);
            xy_hi[1] = std::max(xy_hi[1], positions[i][1] + 0.5 * footprint[1]);
        }

        // Parametric inter-layer (Z) and inter-column (X) thermal barrier / conductor pads
        auto append_thermal_pad = [&](const std::string& pad_id, const std::string& pad_kind,
                                      const PadThermalSpec& pspec, const std::array<double, 3>& center,
                                      const std::array<double, 3>& dims, const std::array<int, 3>& divs) {
            const bool is_ins = (pad_kind == "insulation" || pspec.conductivity_w_per_m_k < 0.5);
            const double rho = pspec.density_kg_m3;
            const double cp = pspec.specific_heat_j_kg_k;
            const double k = pspec.conductivity_w_per_m_k;
            const double vol = std::max(1e-9, dims[0] * dims[1] * dims[2]);
            const double heat_cap = std::max(0.5, rho * cp * vol);
            if (!e["assembly"].contains("passive_cells") || !e["assembly"]["passive_cells"].is_array())
                e["assembly"]["passive_cells"] = json::array();
            e["assembly"]["passive_cells"].push_back({
                {"id", pad_id},
                {"role", "passive"},
                {"material_id", is_ins ? "insulation-pad" : "thermal-conductor-pad"},
                {"geometry", {{"kind", "prismatic"}, {"dimensions_m", {dims[0], dims[1], dims[2]}}}},
                {"pose", {{"position_m", {center[0], center[1], center[2]}}, {"orientation_xyzw", {0.0, 0.0, 0.0, 1.0}}}},
                {"runaway", {{"duration_s", 1.0}, {"energy_j", 0.0}}},
                {"thermal",
                 {{"heat_capacity_j_per_k", heat_cap},
                  {"conductivity_w_per_m_k", {k, k, k}},
                  {"divisions", {divs[0], divs[1], divs[2]}},
                  {"initial_temperature_k", initial_temp_k}}},
            });
            if (!e.contains("metadata") || !e["metadata"].is_object())
                e["metadata"] = json::object();
            if (!e["metadata"].contains("visual_objects") || !e["metadata"]["visual_objects"].is_object())
                e["metadata"]["visual_objects"] = json::object();
            e["metadata"]["visual_objects"][pad_id] = is_ins ? "insulation" : "thermal_conductor";
        };

        const double pack_lx = std::max(0.005, xy_hi[0] - xy_lo[0]);
        const double pack_ly = std::max(0.005, xy_hi[1] - xy_lo[1]);
        const double pack_cx = 0.5 * (xy_lo[0] + xy_hi[0]);
        const double pack_cy = 0.5 * (xy_lo[1] + xy_hi[1]);

        if (layout_res.layers > 1 &&
            (layout_res.inter_layer_pad == "insulation" || layout_res.inter_layer_pad == "conductor") &&
            layout_res.layer_gap_m >= 2.0e-3) {
            // Preserve >= 1.5 mm venting headspace above each lower layer's +Z safety vent cap,
            // placing the thermal barrier / cold plate directly under the upper layer's base.
            const double max_pad_t = std::max(0.5e-3, layout_res.layer_gap_m - 1.5e-3);
            const double pad_t = layout_res.inter_layer_spec.thickness_m > 0.0
                                     ? std::clamp(layout_res.inter_layer_spec.thickness_m, 0.5e-3, max_pad_t)
                                     : std::max(0.8e-3, layout_res.layer_gap_m - std::max(1.5e-3, layout_res.layer_gap_m * 0.40));
            const std::array<int, 3> divs = {std::clamp(layout_res.cols, 1, 4), std::clamp(layout_res.rows, 1, 4), 1};
            for (int l = 0; l + 1 < layout_res.layers; ++l) {
                const double upper_base_z = layout_res.z_centers[l + 1] - 0.5 * footprint[2];
                const double pad_z = upper_base_z - 0.5 * pad_t;
                append_thermal_pad("layer-pad-" + std::to_string(l + 1), layout_res.inter_layer_pad,
                                   layout_res.inter_layer_spec, {pack_cx, pack_cy, pad_z},
                                   {pack_lx, pack_ly, pad_t}, divs);
            }
        }
        if (layout_res.kind == "grid" && layout_res.col_x.size() > 1 &&
            (layout_res.inter_column_pad == "insulation" || layout_res.inter_column_pad == "conductor") &&
            layout_res.xy_gap_m >= 1.3e-3) {
            const double max_pad_tx = std::max(0.5e-3, layout_res.xy_gap_m - 0.8e-3);
            const double pad_tx = layout_res.inter_column_spec.thickness_m > 0.0
                                      ? std::clamp(layout_res.inter_column_spec.thickness_m, 0.5e-3, max_pad_tx)
                                      : std::max(0.6e-3, std::min(layout_res.xy_gap_m * 0.65, max_pad_tx));
            const std::array<int, 3> divs = {1, std::clamp(layout_res.rows, 1, 4), 2};
            for (int l = 0; l < layout_res.layers; ++l) {
                for (std::size_t c = 0; c + 1 < layout_res.col_x.size(); ++c) {
                    const double x_mid = 0.5 * (layout_res.col_x[c] + layout_res.col_x[c + 1]);
                    append_thermal_pad("col-pad-L" + std::to_string(l + 1) + "-C" + std::to_string(c + 1),
                                       layout_res.inter_column_pad, layout_res.inter_column_spec,
                                       {x_mid, pack_cy, layout_res.z_centers[l]},
                                       {pad_tx, pack_ly, footprint[2]}, divs);
                }
            }
        }

        // Optional stack clamping pressure for tightly stacked flat-face (pouch / prismatic) modules.
        // Expressed natively through the directed_geometry connectivity law via geometry_reference_logit z_0(P).
        if (is_clamped_flat) {
            if (!e["assembly"].contains("interfaces") || !e["assembly"]["interfaces"].is_array())
                e["assembly"]["interfaces"] = json::array();
            const double face_area_x = std::max(1e-6, footprint[1] * footprint[2]);
            const double face_area_y = std::max(1e-6, footprint[0] * footprint[2]);
            int clamp_iface_count = 0;
            const auto add_clamped_pair = [&](const std::string& a_id, const std::string& b_id,
                                              const char* face_a, const char* face_b, double area_m2) {
                const auto law = clamped_face_directed_connectivity(area_m2, clamping_pressure_kpa);
                e["assembly"]["interfaces"].push_back({
                    {"id", "clamped-contact:" + a_id + "--" + b_id},
                    {"port_a", a_id + ":case:" + face_a + ":outer"},
                    {"port_b", b_id + ":case:" + face_b + ":outer"},
                    {"law",
                     {{"kind", "directed_geometry"},
                      {"background_conductance_w_per_k", law.background_conductance_w_per_k},
                      {"active_conductance_w_per_k", law.active_conductance_w_per_k},
                      {"geometry_reference_logit", law.geometry_reference_logit},
                      {"destroyed_background_conductance_w_per_k", law.destroyed_background_conductance_w_per_k},
                      {"destroyed_active_conductance_w_per_k", law.destroyed_active_conductance_w_per_k},
                      {"destroyed_geometry_reference_logit", law.destroyed_geometry_reference_logit},
                      {"endpoint_damage_weight", law.endpoint_damage_weight}}},
                });
                ++clamp_iface_count;
            };
            const bool has_col_pad =
                (layout_res.inter_column_pad == "insulation" || layout_res.inter_column_pad == "conductor");
            for (std::size_t i = 0; i < positions.size(); ++i) {
                for (std::size_t j = i + 1; j < positions.size(); ++j) {
                    const double dx = positions[j][0] - positions[i][0];
                    const double dy = positions[j][1] - positions[i][1];
                    const double dz = positions[j][2] - positions[i][2];
                    if (std::abs(dz) > 1e-4) continue;
                    // Adjacent along X (face-to-face)
                    if (!has_col_pad && std::abs(dy) <= 1e-4 &&
                        std::abs(std::abs(dx) - (footprint[0] + layout_res.gap_x_m)) <= 0.3e-3) {
                        if (dx > 0.0)
                            add_clamped_pair(battery_ids[i], battery_ids[j], "+x", "-x", face_area_x);
                        else
                            add_clamped_pair(battery_ids[j], battery_ids[i], "+x", "-x", face_area_x);
                    }
                    // Adjacent along Y (face-to-face)
                    if (std::abs(dx) <= 1e-4 &&
                        std::abs(std::abs(dy) - (footprint[1] + layout_res.gap_y_m)) <= 0.3e-3) {
                        if (dy > 0.0)
                            add_clamped_pair(battery_ids[i], battery_ids[j], "+y", "-y", face_area_y);
                        else
                            add_clamped_pair(battery_ids[j], battery_ids[i], "+y", "-y", face_area_y);
                    }
                }
            }
            if (clamp_iface_count > 0) {
                if (!e.contains("metadata") || !e["metadata"].is_object())
                    e["metadata"] = json::object();
                e["metadata"]["stack_clamping"] = {
                    {"pressure_kpa", clamping_pressure_kpa},
                    {"geometry_reference_logit", clamping_contact_logit(clamping_pressure_kpa)},
                    {"effective_h_w_m2_k", clamped_contact_h_w_m2_k(clamping_pressure_kpa)},
                    {"h_min_w_m2_k", 120.0},
                    {"h_max_w_m2_k", 2200.0},
                    {"p50_kpa", 150.0},
                    {"exponent", 0.85},
                    {"interface_count", clamp_iface_count},
                };
            }
        }

        // Optional trigger heater (added BEFORE enclosure so enclosure wraps both cells & heater)
        if (spec.contains("heater") && spec.at("heater").is_object() && spec.at("heater").value("enabled", true)) {
            const auto& h = spec.at("heater");
            const std::size_t idx = std::min(
                static_cast<std::size_t>(std::max(0, h.value("target_cell_index", 0))),
                battery_ids.size() - 1);
            const std::string target_id = battery_ids[idx];
            const std::string face = h.value("face", "+x");
            const double power_w = std::clamp(h.value("power_w", 100.0), 1.0, 5000.0);
            const double contact_h = std::clamp(h.value("contact_h_w_m2_k", 600.0), 10.0, 20000.0);
            const double capacity_j_k = std::clamp(h.value("capacity_j_per_k", 1.5), 0.1, 500.0);
            const bool temp_ctrl = h.value("temperature_control", true);
            const double ramp_k_s = std::clamp(h.value("ramp_k_per_s", 0.1), 0.0, 20.0);
            const double cutoff_k = std::clamp(h.value("cutoff_temp_c", 500.0), 100.0, 1200.0) + 273.15;
            const double cutoff_rate = std::clamp(h.value("cutoff_rate_k_per_s", 10.0), 0.0, 500.0);
            e = add_external_heater(e, target_id, face, power_w, contact_h, capacity_j_k,
                                    temp_ctrl, ramp_k_s, cutoff_k, cutoff_rate, !temp_ctrl);
        }

        // Optional enclosure + 3D conformal gas mesh
        if (spec.contains("enclosure") && spec.at("enclosure").is_object() &&
            spec.at("enclosure").value("enabled", true) && spec.at("enclosure").value("material", "ABS") != "none") {
            const auto& enc = spec.at("enclosure");
            const auto pre_scenario = scenario_from_json(compile_experiment(e));
            std::array<double, 3> lo{1e9, 1e9, 1e9}, hi{-1e9, -1e9, -1e9};
            for (const auto& c : pre_scenario.cells) {
                const std::array<double, 3> pos{c.position_m.x, c.position_m.y, c.position_m.z};
                if (c.control_volumes) {
                    for (const auto& v : c.control_volumes->volumes) {
                        const std::array<double, 3> vlo{v.bounds_low.x, v.bounds_low.y, v.bounds_low.z};
                        const std::array<double, 3> vhi{v.bounds_high.x, v.bounds_high.y, v.bounds_high.z};
                        for (int a = 0; a < 3; ++a) {
                            lo[a] = std::min(lo[a], pos[a] + vlo[a]);
                            hi[a] = std::max(hi[a], pos[a] + vhi[a]);
                        }
                    }
                } else {
                    std::array<double, 3> half{};
                    if (std::string(name(c.shape)) == "cylinder" && c.dimensions_m.size() >= 2) {
                        half = {c.dimensions_m[0], c.dimensions_m[0], 0.5 * c.dimensions_m[1]};
                    } else if (c.dimensions_m.size() >= 3) {
                        half = {0.5 * c.dimensions_m[0], 0.5 * c.dimensions_m[1], 0.5 * c.dimensions_m[2]};
                    }
                    for (int a = 0; a < 3; ++a) {
                        lo[a] = std::min(lo[a], pos[a] - half[a]);
                        hi[a] = std::max(hi[a], pos[a] + half[a]);
                    }
                }
            }
            const double clearance_m = std::clamp(enc.value("clearance_mm", 8.0), 2.0, 50.0) * 1e-3;
            const std::string venting_mode = enc.value("venting_mode", std::string{});
            const double headspace_m =
                venting_mode == "open_top"
                    ? std::clamp(enc.value("plume_headspace_mm", 80.0), 0.0, 250.0) * 1e-3
                    : 0.0;
            std::array<double, 3> inside_size{}, center{};
            for (int a = 0; a < 3; ++a) {
                inside_size[a] = (hi[a] - lo[a]) + 2.0 * clearance_m;
                center[a] = 0.5 * (lo[a] + hi[a]);
            }
            if (headspace_m > 0.0) {
                inside_size[2] += headspace_m;
                center[2] += 0.5 * headspace_m;
            }
            const std::string enc_id = enc.value("material", "ABS");
            const json props = build_enclosure_properties(enc, inside_size, center, initial_temp_k);
            e = set_enclosure(e, enc_id, "cavity", props);

            // Optional one-click enclosure venting mode / opening size
            const double custom_diam_mm = enc.value("opening_diameter_mm", 0.0);
            if (!venting_mode.empty() || custom_diam_mm > 0.0) {
                json openings = json::array();
                const double min_xy = std::min(inside_size[0], inside_size[1]);
                if (venting_mode == "sealed") {
                    openings = json::array();
                } else if (venting_mode == "open_top") {
                    const double sx = std::max(0.01, 0.85 * inside_size[0]);
                    const double sy = std::max(0.01, 0.85 * inside_size[1]);
                    openings.push_back({{"id", "top-open-rig"},
                                        {"face", "+z"},
                                        {"shape", "rectangle"},
                                        {"center_m", {0.0, 0.0}},
                                        {"size_m", {sx, sy}},
                                        {"role", "passive_vent"}});
                    // Side openings in the plume headspace above cell tops so ambient O2
                    // entrains laterally into the vent plume for native 3D R3 combustion.
                    const double z_band_lo = hi[2] + clearance_m + 0.005;
                    const double z_band_hi = (center[2] + 0.5 * inside_size[2]) - 0.005;
                    const double hz = z_band_hi - z_band_lo;
                    if (hz >= 0.012) {
                        const double cz_rel = 0.5 * (z_band_lo + z_band_hi) - center[2];
                        const double wy = std::max(0.01, 0.80 * inside_size[1]);
                        const double wx = std::max(0.01, 0.80 * inside_size[0]);
                        // axis=0 (±x): (u,v)=(y,z); axis=1 (±y): (u,v)=(z,x)
                        openings.push_back({{"id", "plume-plusx"}, {"face", "+x"}, {"shape", "rectangle"},
                                            {"center_m", {0.0, cz_rel}}, {"size_m", {wy, hz}}, {"role", "passive_vent"}});
                        openings.push_back({{"id", "plume-minusx"}, {"face", "-x"}, {"shape", "rectangle"},
                                            {"center_m", {0.0, cz_rel}}, {"size_m", {wy, hz}}, {"role", "passive_vent"}});
                        openings.push_back({{"id", "plume-plusy"}, {"face", "+y"}, {"shape", "rectangle"},
                                            {"center_m", {cz_rel, 0.0}}, {"size_m", {hz, wx}}, {"role", "passive_vent"}});
                        openings.push_back({{"id", "plume-minusy"}, {"face", "-y"}, {"shape", "rectangle"},
                                            {"center_m", {cz_rel, 0.0}}, {"size_m", {hz, wx}}, {"role", "passive_vent"}});
                    }
                } else {
                    const double diam_m = custom_diam_mm > 0.0
                                              ? std::clamp(custom_diam_mm * 1e-3, 0.004, 0.90 * min_xy)
                                              : std::clamp(0.45 * min_xy, 0.015, 0.90 * min_xy);
                    openings.push_back({{"id", "top-opening"},
                                        {"face", "+z"},
                                        {"shape", "circle"},
                                        {"center_m", {0.0, 0.0}},
                                        {"size_m", {diam_m, diam_m}},
                                        {"role", "passive_vent"}});
                }
                e = set_enclosure_openings(e, enc_id, openings);
            }

            // Apply validated multi-cell gas-mesh solver & transport settings so 3D conformal
            // enclosure meshes step stably through high-flux venting and thermal runaway cascades.
            auto& gn = e["assembly"]["gas_network"];
            gn["averaged_payload_iterations"] = 64;
            gn["averaged_pressure_iterations"] = 8192;
            gn["coupled_gas_films"] = true;
            gn["coupled_transport_interval_s"] = 0.025;
            gn["free_gas_response_only"] = true;
            gn["max_fraction_per_step"] = 0.02;
            gn["max_temperature_step_k"] = 2.0;
            gn["mixing_diffusivity_m2_s"] = 0.00018;
            gn["mixing_flow_fraction"] = 0.72;
            gn["mixing_length_cap_m"] = 0.05;
            gn["mixing_connectivity"] = {
                {"kind", "directed_geometry"},
                {"active_conductance_w_per_k", 1.98},
                {"background_conductance_w_per_k", 0.01},
                {"destroyed_active_conductance_w_per_k", 0.0},
                {"destroyed_background_conductance_w_per_k", 1.0},
                {"endpoint_damage_weight", 0.0},
                {"geometry_reference_logit", 0.0}};
            gn["pressure_pattern_predictor"] = false;
            gn["reactive_transit"] = true;
            gn["reference_temperature_k"] = initial_temp_k;
            gn["shell_pressure_average_s"] = 5.0;
            gn["surface_connectivity"] = {
                {"reference_temperature_k", 298.15},
                {"temperature_log_response",
                 {{298.15, 0.0}, {600.0, 1.0986122886681098}, {1200.0, 2.302585092994046}}}};
            gn["thermal_stirring_coefficient"] = 0.0;
            gn["thermal_stirring_length_m"] = 0.02;

            // Keep all initial gas compartment temperatures synchronized with cell initial_temp_k
            // so LTE pore mixtures always satisfy the common initial temperature invariant.
            if (gn.contains("compartments") && gn["compartments"].is_array()) {
                for (auto& g : gn["compartments"]) {
                    const double old_t = g.value("initial_temperature_k", 298.15);
                    if (std::abs(old_t - initial_temp_k) > 1e-9) {
                        g["initial_temperature_k"] = initial_temp_k;
                        if (g.contains("initial_mass_kg") && old_t > 0.0 && initial_temp_k > 0.0)
                            g["initial_mass_kg"] = g["initial_mass_kg"].get<double>() * (old_t / initial_temp_k);
                    }
                }
            }

            if (enc.value("oxygen_free", false)) {
                for (auto& g : e["assembly"]["gas_network"]["compartments"]) {
                    if (g.value("id", "") == "cavity") {
                        g["initial_oxidizer_mass_fraction"] = 0.0;
                        if (g.contains("ambient_boundary") && g["ambient_boundary"].is_object())
                            g["ambient_boundary"]["oxidizer_mass_fraction"] = 0.0;
                    }
                }
                if (e["assembly"].contains("gas_meshes") && e["assembly"]["gas_meshes"].contains(enc_id)) {
                    e["assembly"]["gas_meshes"][enc_id]["opening_ambient"] = {
                        {"pressure_pa", 101325.0},
                        {"temperature_k", initial_temp_k},
                        {"oxidizer_mass_fraction", 0.0}};
                }
            }
        }

        // Optional external cold plate / heat sink (works both with enclosure and on open rack)
        const json* ext_cp_ptr = nullptr;
        if (spec.contains("external_cooling") && spec.at("external_cooling").is_object())
            ext_cp_ptr = &spec.at("external_cooling");
        else if (spec.contains("enclosure") && spec.at("enclosure").is_object() &&
                 spec.at("enclosure").contains("external_cooling") &&
                 spec.at("enclosure").at("external_cooling").is_object())
            ext_cp_ptr = &spec.at("enclosure").at("external_cooling");

        if (ext_cp_ptr && ext_cp_ptr->value("enabled", false)) {
            const auto& cp = *ext_cp_ptr;
            const std::string mount = cp.value("mount", std::string("bottom"));
            const double coolant_c = std::clamp(cp.value("coolant_temp_c", 25.0), -30.0, 80.0);
            const double coolant_k = coolant_c + 273.15;
            const double h_eff = std::clamp(cp.value("h_eff_w_m2k", 1200.0), 10.0, 20000.0);
            const double tim_mm = std::clamp(cp.value("tim_thickness_mm", 1.5), 0.0, 20.0);
            const double tim_k = std::clamp(cp.value("tim_k_w_mk", 2.0), 0.05, 50.0);
            const double plate_mm = std::clamp(cp.value("plate_thickness_mm", 8.0), 1.0, 40.0);
            const bool charge_only =
                cp.value("charge_only", false) || cp.value("schedule", std::string("always")) == "charge_only";
            const double tim_m = tim_mm * 1e-3;
            const double plate_m = plate_mm * 1e-3;
            const double h_series = 1.0 / std::max(1e-6, (tim_m / tim_k) + (plate_m / 167.0) + (1.0 / h_eff));

            if (!e.contains("metadata") || !e["metadata"].is_object())
                e["metadata"] = json::object();
            e["metadata"]["external_cooling"] = {
                {"enabled", true},
                {"mount", mount},
                {"coolant_temp_c", coolant_c},
                {"h_eff_w_m2k", h_eff},
                {"tim_thickness_mm", tim_mm},
                {"tim_k_w_mk", tim_k},
                {"plate_thickness_mm", plate_mm},
                {"h_combined_w_m2k", h_series},
                {"schedule", charge_only ? "charge_only" : "always"},
                {"charge_only", charge_only},
            };

            std::vector<std::string> mount_faces;
            if (mount == "bottom") mount_faces = {"-z"};
            else if (mount == "top_bottom") mount_faces = {"-z", "+z"};
            else if (mount == "sides_x") mount_faces = {"-x", "+x"};
            else if (mount == "sides_y") mount_faces = {"-y", "+y"};
            else mount_faces = {"-z"};

            const auto contact_law = [](double g) -> json {
                return {{"kind", "directed_geometry"},
                        {"background_conductance_w_per_k", 0.01 * g},
                        {"active_conductance_w_per_k", 1.98 * g}};
            };

            const bool has_encl = e.contains("metadata") && e["metadata"].contains("editor_enclosures") &&
                                  e["metadata"]["editor_enclosures"].is_object() &&
                                  !e["metadata"]["editor_enclosures"].empty();
            if (has_encl) {
                const auto& reg = e["metadata"]["editor_enclosures"];
                const std::string enc_id = reg.begin().key();
                const auto& ep = reg.at(enc_id).at("properties");
                const auto esize = ep.at("inside_dimensions_m").get<std::array<double, 3>>();
                const auto ecen = ep.at("position_m").get<std::array<double, 3>>();
                const double wt = ep.at("thickness_m").get<double>();
                if (!e["conditions"].contains("boundaries") || !e["conditions"]["boundaries"].is_array())
                    e["conditions"]["boundaries"] = json::array();
                for (const auto& f : mount_faces) {
                    const std::string wid = enc_id + "-" + (f[0] == '+' ? "plus" : "minus") + f[1];
                    const std::string pid = wid + ":outer";
                    const int axis = (f[1] == 'x') ? 0 : (f[1] == 'y' ? 1 : 2);
                    const int u = (axis + 1) % 3, v = (axis + 2) % 3;
                    const double sign = (f[0] == '+') ? 1.0 : -1.0;
                    const double area = (esize[u] + 2.0 * wt) * (esize[v] + 2.0 * wt);
                    const double g_cp = h_series * area;
                    // Upgrade outer convective boundary on the mounted wall face to the cold plate sink
                    auto& bnds = e["conditions"]["boundaries"];
                    bnds.erase(std::remove_if(bnds.begin(), bnds.end(),
                                              [&](const json& b) { return b.value("port_id", std::string{}) == pid; }),
                               bnds.end());
                    bnds.push_back({{"id", pid + "-coldplate"},
                                    {"port_id", pid},
                                    {"temperature_k", coolant_k},
                                    {"conductance_w_per_k", g_cp},
                                    {"connectivity", contact_law(g_cp)}});
                    // Add physical aluminum cold plate solid outside the enclosure wall for 3D rendering
                    std::array<double, 3> pdims = {esize[0] + 2.0 * wt, esize[1] + 2.0 * wt, esize[2] + 2.0 * wt};
                    std::array<double, 3> ppos = ecen;
                    pdims[axis] = plate_m;
                    ppos[axis] = ecen[axis] + sign * (0.5 * esize[axis] + wt + std::max(0.5e-3, tim_m) + 0.5 * plate_m);
                    PadThermalSpec al_spec;
                    al_spec.conductivity_w_per_m_k = 167.0;
                    al_spec.density_kg_m3 = 2700.0;
                    al_spec.specific_heat_j_kg_k = 900.0;
                    al_spec.thickness_m = plate_m;
                    append_thermal_pad("cold-plate-" + std::string(f[0] == '+' ? "plus" : "minus") + f[1],
                                       "conductor", al_spec, ppos, pdims, {1, 1, 1});
                }
            } else {
                // Open rack: place physical aluminum cold plate solid + coolant boundary + TIM contact to outer cells
                const double z_lo = layout_res.z_centers.front() - 0.5 * footprint[2];
                const double z_hi = layout_res.z_centers.back() + 0.5 * footprint[2];
                const double pack_lz = std::max(0.005, z_hi - z_lo);
                const double pack_cz = 0.5 * (z_lo + z_hi);
                if (!e["assembly"].contains("ports") || !e["assembly"]["ports"].is_array())
                    e["assembly"]["ports"] = json::array();
                if (!e["assembly"].contains("interfaces") || !e["assembly"]["interfaces"].is_array())
                    e["assembly"]["interfaces"] = json::array();
                if (!e["conditions"].contains("boundaries") || !e["conditions"]["boundaries"].is_array())
                    e["conditions"]["boundaries"] = json::array();
                for (const auto& f : mount_faces) {
                    const int axis = (f[1] == 'x') ? 0 : (f[1] == 'y' ? 1 : 2);
                    const int u = (axis + 1) % 3, v = (axis + 2) % 3;
                    const double sign = (f[0] == '+') ? 1.0 : -1.0;
                    const std::string cid = "cold-plate-" + std::string(f[0] == '+' ? "plus" : "minus") + f[1];
                    std::array<double, 3> pdims = {pack_lx, pack_ly, pack_lz};
                    std::array<double, 3> ppos = {pack_cx, pack_cy, pack_cz};
                    const double pack_half = 0.5 * pdims[axis];
                    pdims[axis] = plate_m;
                    ppos[axis] = ppos[axis] + sign * (pack_half + std::max(0.5e-3, tim_m) + 0.5 * plate_m);
                    PadThermalSpec al_spec;
                    al_spec.conductivity_w_per_m_k = 167.0;
                    al_spec.density_kg_m3 = 2700.0;
                    al_spec.specific_heat_j_kg_k = 900.0;
                    al_spec.thickness_m = plate_m;
                    append_thermal_pad(cid, "conductor", al_spec, ppos, pdims, {1, 1, 1});
                    const double p_area = pdims[u] * pdims[v];
                    std::array<double, 3> n_out{0.0, 0.0, 0.0}, pt_out{0.0, 0.0, 0.0};
                    n_out[axis] = sign;
                    pt_out[axis] = sign * 0.5 * plate_m;
                    const std::string out_pid = cid + ":outer";
                    const std::string in_pid = cid + ":inner";
                    e["assembly"]["ports"].push_back({{"id", out_pid}, {"cell_id", cid}, {"frame", "local"},
                                                      {"surface", f}, {"centroid_m", pt_out}, {"normal", n_out},
                                                      {"area_m2", p_area}, {"rectangle_m", {pdims[u], pdims[v]}}});
                    e["assembly"]["ports"].push_back({{"id", in_pid}, {"cell_id", cid}, {"frame", "local"},
                                                      {"surface", std::string(sign > 0 ? "-" : "+") + f[1]},
                                                      {"centroid_m", {-pt_out[0], -pt_out[1], -pt_out[2]}},
                                                      {"normal", {-n_out[0], -n_out[1], -n_out[2]}},
                                                      {"area_m2", p_area}, {"rectangle_m", {pdims[u], pdims[v]}}});
                    e["conditions"]["boundaries"].push_back({{"id", out_pid + "-coolant"},
                                                             {"port_id", out_pid},
                                                             {"temperature_k", coolant_k},
                                                             {"conductance_w_per_k", h_eff * p_area},
                                                             {"connectivity", contact_law(h_eff * p_area)}});
                    const double h_tim = tim_k / std::max(2e-4, tim_m);
                    const bool is_cyl = (geom_kind == "cylinder");
                    for (std::size_t i = 0; i < positions.size(); ++i) {
                        const double edge = positions[i][axis] + sign * 0.5 * footprint[axis];
                        const double target_edge = (axis == 0 ? (sign > 0 ? xy_hi[0] : xy_lo[0])
                                                  : axis == 1 ? (sign > 0 ? xy_hi[1] : xy_lo[1])
                                                              : (sign > 0 ? z_hi : z_lo));
                        if (std::abs(edge - target_edge) > 3e-3) continue;
                        const std::string cell_face = (is_cyl && axis != 2) ? std::string("side") : f;
                        const double c_area = (is_cyl && axis == 2)
                                                  ? (3.14159265358979323846 * 0.25 * footprint[0] * footprint[0])
                                                  : (footprint[u] * footprint[v] * (is_cyl ? 0.5 : 1.0));
                        e["assembly"]["interfaces"].push_back({
                            {"id", "tim:" + cid + "--" + battery_ids[i]},
                            {"port_a", in_pid},
                            {"port_b", battery_ids[i] + ":case:" + cell_face + ":outer"},
                            {"law", contact_law(h_tim * c_area)},
                        });
                    }
                }
            }
        }

        // Simulation numerics
        if (spec.contains("simulation") && spec.at("simulation").is_object()) {
            const auto& sim = spec.at("simulation");
            auto& num = e["numerics"]["simulation"];
            if (sim.contains("duration_s"))
                num["duration_s"] = std::clamp(sim.at("duration_s").get<double>(), 1.0, 86400.0);
            if (sim.contains("max_dt_s"))
                num["max_dt_s"] = std::clamp(sim.at("max_dt_s").get<double>(), 1e-4, 2.0);
            if (sim.contains("minimum_dt_s")) {
                const double raw_min = sim.at("minimum_dt_s").get<double>();
                const double max_dt = num.value("max_dt_s", 0.2);
                num["minimum_dt_s"] = raw_min <= 0.0 ? 0.0 : std::clamp(raw_min, 0.005, max_dt);
            }
            if (sim.contains("output_interval_s"))
                num["output_interval_s"] = std::clamp(sim.at("output_interval_s").get<double>(), 0.05, 60.0);
        }

        // Final full validation & preflight metrics
        const auto compiled = compile_experiment(e);
        const auto scenario = scenario_from_json(compiled);
        std::uint64_t battery_cells = 0, voxels = scenario.gas_compartments.size();
        for (const auto& c : scenario.cells) {
            if (c.is_battery)
                ++battery_cells;
            voxels += c.control_volumes
                          ? c.control_volumes->volumes.size()
                          : static_cast<std::uint64_t>(std::max(1, c.thermal_divisions[0])) *
                                static_cast<std::uint64_t>(std::max(1, c.thermal_divisions[1])) *
                                static_cast<std::uint64_t>(std::max(1, c.thermal_divisions[2]));
        }

        json response = {{"valid", true},
                         {"build_id", build_id()},
                         {"battery_ids", battery_ids},
                         {"preflight",
                          {{"battery_cells", battery_cells},
                           {"total_objects", scenario.cells.size()},
                           {"grid_voxels", voxels},
                           {"duration_s", scenario.settings.duration_s}}},
                         {"experiment", e}};
        if (!derived_cell.is_null())
            response["derived_cell"] = derived_cell;
        out << response.dump() << '\n';
        return 0;
    } catch (const std::exception& ex) {
        out << json{{"valid", false}, {"build_id", build_id()}, {"error", ex.what()}}.dump() << '\n';
        return 2;
    }
}
} // namespace battery::job
