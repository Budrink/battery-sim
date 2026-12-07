#include "editor/editor_internal.hpp"
namespace battery::ui {
void ExperimentEditor::Impl::commit_editor_changes(bool force_validation) {
    if (shell_dirty || enclosure_dirty || shape_dirty || opening_dirty)
        commit_panel_edits();
    document.commit_changes();
    if (synchronized_model_revision != document.revision()) {
        model_edits.synchronize(document.draft);
        synchronized_model_revision = document.revision();
        if (model_edits.pending()) model_edits.request_validation();
    }
    const bool requested = model_edits.take_validation_request();
    if ((requested || force_validation) && model_edits.pending()) {
        (void)document.snapshot();
        if (model_edits.commit_valid(document.draft, document.revision())) {
            document.field_changed("validated material model");
            document.commit_changes();
            synchronized_model_revision = document.revision();
        }
    }
}
ExperimentEditor::ExperimentEditor() : impl_(std::make_unique<Impl>()) {
    impl_->camera.distance = 1.5f;
    impl_->visual.show_ports = false;
    impl_->visual.show_interfaces = false;
    impl_->visual.show_gas = false;
    impl_->visual.show_combustion = false; // initial-state editor, not a running reactor
    impl_->visual.battery_surface_opacity = .65f;
    impl_->visual.show_gas = false;
    impl_->visual.show_enclosure = true;
}
ExperimentEditor::~ExperimentEditor() = default;
void ExperimentEditor::select_object(const std::string& id) {
    if (impl_->document.draft.is_null())
        return;
    const auto& a = impl_->document.draft.at("assembly");
    for (const auto* list : {"batteries", "passive_cells"})
        if (a.contains(list))
            for (const auto& object : a.at(list))
                if (object.at("id") == id) {
                    impl_->selected = id;
                    impl_->case_opening_selection.id.clear();
                }
}
std::optional<nlohmann::json> ExperimentEditor::take_run() {
    auto result = std::move(impl_->pending);
    impl_->pending.reset();
    return result;
}
void ExperimentEditor::request_run() {
    auto& p = *impl_;
    p.stop_requested = true; // also on validation failure
    p.pending.reset();
    try {
        p.commit_editor_changes(true);
        if (p.model_edits.pending() || p.shell_dirty || p.enclosure_dirty || p.shape_dirty || p.opening_dirty)
            throw std::runtime_error("Correct the marked input or discard it before running.");
        p.pending = p.document.compile();
        p.message = "Starting new snapshot; previous simulation will be released first.";
    } catch (const std::exception& e) {
        p.message = std::string("Simulation NOT started; previous run will be released. ") + e.what();
    }
}
bool ExperimentEditor::take_stop_request() {
    const bool requested = impl_->stop_requested;
    impl_->stop_requested = false;
    return requested;
}
void ExperimentEditor::report_run_error(const std::string& error) {
    impl_->message = "Simulation NOT started. Previous run stopped and released. " + error;
    open = true;
    focus_requested = true;
}
} // namespace battery::ui
