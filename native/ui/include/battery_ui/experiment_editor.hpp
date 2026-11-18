#pragma once
#include "battery_ui/editor_document.hpp"
#include <memory>
#include <optional>
namespace battery::ui {
class ExperimentEditor {
  public:
    ExperimentEditor();
    ~ExperimentEditor();
    bool open = false;
    bool focus_requested = false, viewer_focus_requested = false;
    void show() {
        open = true;
        focus_requested = true;
    }
    void try_load(const std::string& path);
    void select_object(const std::string& id);
    void draw();
    void request_run();
    std::optional<nlohmann::json> take_run();
    bool take_stop_request();
    void report_run_error(const std::string&);

  private:
    friend struct ExperimentEditorTestAccess;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace battery::ui
