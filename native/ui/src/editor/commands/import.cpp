#include "editor/editor_internal.hpp"
#include "battery_native/contracts/experiment_contract.hpp"
#include "battery_native/contracts/experiment_editing.hpp"
#include "battery_native/contracts/enclosure_openings.hpp"
#include "battery_native/scenario_document.hpp"
#include <algorithm>
#include <filesystem>
#include <vector>
namespace battery::ui {
using J = nlohmann::json;

namespace {
std::filesystem::path resolve_laboratory_demo(const std::string& hint_path) {
    namespace fs = std::filesystem;
    std::vector<fs::path> candidates = {
        "examples/contracts/laboratory-demo.json",
        "../examples/contracts/laboratory-demo.json",
        "../../examples/contracts/laboratory-demo.json",
    };
    if (!hint_path.empty()) {
        const auto base = fs::absolute(hint_path).parent_path();
        candidates.insert(candidates.begin(), base / "laboratory-demo.json");
        candidates.insert(candidates.begin() + 1, base.parent_path() / "laboratory-demo.json");
    }
    for (const auto& c : candidates) {
        std::error_code ec;
        if (fs::exists(c, ec) && fs::is_regular_file(c, ec))
            return fs::weakly_canonical(c, ec);
    }
    return "examples/contracts/laboratory-demo.json";
}

const BatteryCatalog::Entry* pick_demo_preset(const BatteryCatalog& catalog) {
    const auto& entries = catalog.entries();
    if (entries.empty())
        return nullptr;
    for (const auto& e : entries)
        if (e.id == "lg-inr18650hg2")
            return &e;
    for (const auto& e : entries)
        if (e.model.contains("geometry") && e.model.at("geometry").value("kind", "") == "cylinder")
            return &e;
    return &entries.front();
}

} // namespace

void ExperimentEditor::Impl::reset_after_load(const std::string& message) {
    import_error.clear();
    pending.reset();
    const auto cases = editable_enclosures(document.draft);
    enclosure_id = cases.empty() ? "case" : cases.begin().key();
    enclosure_loaded.clear();
    enclosure_properties = nullptr;
    enclosure_source = nullptr;
    enclosure_cache_revision.reset();
    shell_owner.clear();
    shell_source = nullptr;
    shell_cache_revision.reset();
    shell_cache_face = -1;
    shell_cache_owner.clear();
    shape_owner.clear();
    shape_source = nullptr;
    model_selected_battery.clear();
    model_index = 0;
    heater_target.clear();
    model_edits.clear();
    synchronized_model_revision.reset();
    shell_dirty = enclosure_dirty = shape_dirty = opening_dirty = false;
    panel_errors.clear();
    panel_attempt = nullptr;
    file_path = document.path.string();
    selected = document.draft["assembly"]["batteries"][0].at("id");
    heater_target = selected;
    case_opening_selection = {};
    case_opening_error.clear();
    place_case_opening = false;
    preview_updates.reset();
    preview_error.clear();
    section = EditorSection::Assembly;
    this->message = message;
}

void ExperimentEditor::Impl::begin_new_laboratory(bool with_demo_heater) {
    const auto starter = resolve_laboratory_demo(file_path);
    try {
        EditorDocument next;
        next.load(starter);
        auto draft = prepare_new_laboratory(next.draft);
        battery_catalog.ensure_loaded(starter.string());
        std::string note = "New laboratory: one catalog cell in a cavity.";
        {
            const auto* preset = pick_demo_preset(battery_catalog);
            if (!preset)
                throw std::runtime_error("Battery catalog is empty; cannot build the demo cell");
            const auto bid = draft.at("assembly").at("batteries").at(0).at("id").get<std::string>();
            draft = apply_battery_model_preset(draft, preset->model, 0, bid);
            for (auto& b : draft.at("assembly").at("batteries"))
                if (b.at("id") == bid) {
                    b["initial_state"]["charged_fraction"] = 1.0;
                    b["initial_state"]["aging_fraction"] = 0.0;
                    b["initial_state"]["precursor_fraction"] = 0.0;
                }
            if (with_demo_heater) {
                const bool cylinder = preset->model.at("geometry").value("kind", "") == "cylinder";
                draft = add_external_heater(draft, bid, cylinder ? "wrap" : "+x", 5.0, 500.0, 5.0, false, 0.1,
                                            773.15, 0.0, true);
                note = "Demo ready: " + preset->label + " + external heater.";
            } else {
                note = "New laboratory: " + preset->label + ".";
            }
        }
        const auto compiled = compile_experiment(draft);
        const auto scene = scenario_from_json(compiled);
        (void)build_thermal_mesh(scene);
        next.draft = std::move(draft);
        next.path = std::filesystem::path("examples/contracts/untitled-laboratory.json");
        next.dirty = true;
        next.sidecar["experiment_id"] = next.draft.at("id");
        document = std::move(next);
        reset_after_load(note);
        if (with_demo_heater && !document.draft.at("assembly").at("passive_cells").empty())
            selected = document.draft.at("assembly").at("passive_cells").back().at("id").get<std::string>();
    } catch (const std::exception& e) {
        import_error = "New laboratory failed: " + std::string(e.what());
        message = import_error;
    }
}

void ExperimentEditor::try_load(const std::string& path) {
    auto& p = *impl_;
    p.file_path = path;
    try {
        // Validate the entire candidate before replacing a usable draft. A
        // syntactically valid JSON file may still contain an invalid graph.
        EditorDocument next;
        next.load(path);
        const auto compiled = next.compile();
        const auto scene = scenario_from_json(compiled);
        (void)build_thermal_mesh(scene);
        p.document = std::move(next);
        try {
            const auto layout = p.document.sidecar.value("layout", nlohmann::json::object());
            if (layout.contains("preview_orbit")) {
                const auto& orbit = layout.at("preview_orbit");
                p.camera.yaw = orbit.value("yaw_rad", p.camera.yaw);
                p.camera.pitch = std::clamp(orbit.value("pitch_rad", p.camera.pitch), -1.4f, 1.4f);
                p.camera.distance = std::clamp(orbit.value("distance_scale", p.camera.distance), .55f, 6.f);
            }
        } catch (const std::exception&) {
        } // optional, UI-owned view metadata
        p.reset_after_load("Imported: " + p.document.draft.at("name").get<std::string>() +
                           ". Preview shows this file; Run simulation starts it. The running simulation is "
                           "unchanged.");
    } catch (const std::exception& e) {
        p.import_error = "Import failed: " + std::string(e.what());
        p.message = p.import_error;
    }
}
} // namespace battery::ui
