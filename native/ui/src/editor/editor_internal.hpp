#pragma once
#include "battery_ui/experiment_editor.hpp"
#include "battery_native/render/renderer.hpp"
#include "battery_ui/preview_updates.hpp"
#include "battery_ui/opening_selection.hpp"
#include "battery_ui/experiment_files.hpp"
#include "battery_ui/battery_catalog.hpp"
#include "battery_ui/layer_catalog.hpp"
#include "editor/forms/heater_controller_panel.hpp"
#include "editor/state/model_edits.hpp"
#include "editor/help/editor_sections.hpp"
#include <optional>
#include <future>
#include <functional>

namespace battery::ui {
struct ExperimentEditor::Impl {
    // Document and uncommitted inputs. Never the running simulation's state.
    EditorDocument document;
    std::string file_path, message, selected;
    std::string heater_target;
    std::string model_selected_battery;
    std::size_t model_index = 0;
    ModelEdits model_edits;
    std::optional<std::uint64_t> synchronized_model_revision;
    EditorSection section = EditorSection::Assembly;
    bool show_preview = true;
    std::string help_search;
    bool shell_dirty = false, enclosure_dirty = false, shape_dirty = false, opening_dirty = false;
    std::map<std::string, std::string> panel_errors;
    nlohmann::json panel_attempt;
    std::optional<nlohmann::json> pending;
    bool stop_requested = false;
    // File browser and import flow (views/ and commands/import.cpp).
    bool browser = false, import_requested = false;
    bool save_as_popup = false;
    std::string save_as_path;
    std::string import_error;
    ExperimentFiles files;
    BatteryCatalog battery_catalog;
    LayerCatalog layer_catalog;
    std::size_t catalog_preset_index = 0;
    bool tool_use_existing_model = true;
    int placement_tool = 0; // 0 select/orbit, 1 battery, 2 heater
    bool add_grid_popup = false;
    int grid_rows = 2, grid_cols = 2;
    double grid_gap_mm = 2.0;
    std::string element_filter;
    std::string hovered_cell_id;
    std::string scene_drag_cell;
    bool scene_drag_moved = false;
    std::array<double, 3> scene_drag_start_pos{};
    std::array<double, 3> scene_drag_current_pos{};
    std::array<double, 3> scene_drag_applied_delta{};
    std::array<double, 2> scene_drag_grab_offset{};
    float scene_drag_start_mouse_y = 0.f;
    std::string scene_drag_blocked_by;
    std::size_t law_chemistry_index = 0; // 0 = none
    std::size_t law_fixture_index = 0;   // 0 = none
    int aging_state_index = 0;          // 0 Fresh, 1 C2, 2 C1
    std::string catalog_apply_error;
    // Datasheet cell builder draft (desktop parity with browser/cloud builder).
    int ds_chemistry_index = 0; // 0 selected catalog cell, 1..9 calibrated chemistry families
    int ds_geometry_kind = 0;   // 0 cylinder, 1 prismatic, 2 pouch
    int ds_shell_material = 0;  // 0 preset, 1 steel, 2 aluminum, 3 pouch_laminate
    int ds_resistance_kind = 0; // 0 dcir, 1 acir_1khz
    bool ds_initialized = false;
    double ds_diameter_mm = 26.0, ds_height_mm = 65.0;
    double ds_thickness_mm = 20.0, ds_width_mm = 100.0, ds_prism_height_mm = 120.0;
    double ds_wall_mm = 0.25;
    double ds_capacity_ah = 2.5, ds_nominal_voltage_v = 3.301, ds_mass_g = 76.0;
    double ds_resistance_mohm = 42.5, ds_vent_pressure_mpa = 1.5;
    std::string ds_custom_id = "custom-cell";
    std::string ds_error;
    std::string ds_active_chem_name = "LFP";
    nlohmann::json ds_derived_preview;
    std::string ds_preview_error;
    // Isolated single-cell 3D preview for the Cell Designer tab (matches Tungar Cloud UI).
    SceneRenderer cell_preview_renderer;
    bool cell_renderer_ready = false;
    OrbitCamera cell_camera{-0.65f, 0.34f, 1.55f};
    bool cell_auto_spin = true;
    unsigned cell_preview_tex = 0;
    int cell_preview_w = 0, cell_preview_h = 0;
    std::string cell_preview_key;
    Scenario cell_preview_scenario;
    ThermalMesh cell_preview_mesh;
    VisualFrame cell_preview_frame;
    VisualGeometry cell_preview_geometry;
    struct PreviewResult {
        nlohmann::json compiled;
        Scenario scenario;
        ThermalMesh mesh;
        VisualFrame frame;
        VisualGeometry geometry;
    };
    struct EditResult {
        nlohmann::json draft;
        std::string selected, message;
        std::optional<PreviewResult> preview;
    };
    std::future<EditResult> edit_job;
    std::uint64_t edit_job_revision = 0;
    std::shared_ptr<const nlohmann::json> edit_source;
    std::string edit_job_label;
    std::string law_apply_error;
    // Per-revision caches to avoid 60 Hz JSON deep copies/comparisons.
    std::optional<std::uint64_t> enclosure_cache_revision;
    nlohmann::json enclosure_cache;
    std::optional<std::uint64_t> shell_cache_revision;
    int shell_cache_face = -1;
    std::string shell_cache_owner;
    float sidecar_saved_yaw = 1e9f, sidecar_saved_pitch = 1e9f, sidecar_saved_dist = 1e9f;
    std::string sidecar_saved_selected;
    // Panel drafts: editing a field must not change the compiled scenario yet.
    bool parallel = true, voltage_source = true;
    float source_value = 4.2f, emf = 3.65f;
    int face = 0;
    int shell_face = 5, opening_kind = 0;
    std::string enclosure_id = "case", enclosure_gas = "cavity", enclosure_loaded;
    nlohmann::json enclosure_properties, enclosure_source;
    bool place_case_opening = false;
    int case_opening_shape = 0;
    OpeningSelection case_opening_selection;
    std::string case_opening_face = "+z", case_opening_role = "passive_vent", case_opening_error;
    double case_opening_relief_kpa = 20.0;
    double case_opening_size_mm[2]{20, 20}, case_opening_center_mm[2]{0, 0};
    int flow_pair_axis = 0;
    std::string flow_panel_error;
    nlohmann::json shell_source, face_material, face_channel;
    std::string shell_owner, gas_destination;
    double opening_pressure_kpa = 80, area_rate = 1, fracture_energy = 200;
    bool shell_explicit_routes = false;
    double shell_neighbor_weakening = .5, shell_fragment_percent = .5;
    std::uint64_t shell_seed = 1;
    double weak_factor = .4, weak_size_mm = 1, valve_center_mm[2]{0, 0};
    std::string shape_owner;
    nlohmann::json shape_source;
    int shape_kind = 0;
    double shape_dimensions_mm[3]{20, 20, 65};
    // Isolated initial-state preview (preview/). It never advances physics.
    SceneRenderer preview_renderer;
    bool renderer_ready = false;
    PreviewUpdates preview_updates;
    std::future<PreviewResult> preview_job;
    std::shared_ptr<const nlohmann::json> preview_job_source;
    std::uint64_t preview_job_revision = 0;
    std::string preview_error;
    unsigned preview_texture = 0;
    int preview_width = 0, preview_height = 0, preview_selected = -2;
    OrbitCamera rendered_camera;
    bool preview_ready = false; // CPU snapshot only; no resident preview solver
    std::uint64_t preview_revision = 0;
    Scenario preview_scenario;
    ThermalMesh preview_mesh;
    VisualFrame preview_frame;
    VisualGeometry preview_geometry;
    OrbitCamera camera;
    VisualSettings visual;
    VisualSettings rendered_visual;
    nlohmann::json preview_source, preview_compiled;
    // Implementations are grouped by responsibility, not one large draw method.
    static PreviewResult build_preview_from_draft(const nlohmann::json& draft);
    void refresh_preview();
    void update_preview();
    void install_preview_result(PreviewResult result, std::uint64_t revision);
    const nlohmann::json& cached_enclosures();
    void draw_preview();
    void draw_browser();
    void draw_reference();
    void commit_panel_edits();
    void commit_editor_changes(bool force_validation = false);
    void draw_assembly();
    void draw_toolbox();
    void start_edit(std::string label, std::function<EditResult(const nlohmann::json&)> operation);
    void poll_edit();
    void begin_new_laboratory(bool with_demo_heater);
    void reset_after_load(const std::string& message);
    void place_catalog_battery(std::size_t index, const std::vector<double>& position);
    void add_cell_next_to_selected();
    void add_battery_grid(int rows, int cols, double gap_mm);
    void apply_catalog_battery(std::size_t index, const std::string& battery_id);
    void place_heater(const std::string& battery_id);
    void delete_selected();
    bool draw_battery_shape();
    void draw_circuit();
    void draw_heating();
    void draw_models();
    void draw_cell_designer_preview();
    void draw_gas_model();
    void draw_run_settings();
    void draw_connections();
    void draw_cooling();
    void draw_circuit_properties();
    void draw_shell();
    void draw_shell_randomness();
    void draw_enclosure();
    void fit_enclosure_to_assembly(nlohmann::json& properties, double margin_m = 0.015);
    void create_auto_fit_case();
    void draw_case_openings();
    void draw_enclosure_medium_and_flow();
    void place_opening_at(int wall, Vec3 point);
    void select_case_opening(const nlohmann::json&);
    void add_case_opening();
    bool commit_case_opening(const std::string& case_id, const std::string& face,
                             std::array<double, 2> center_m);
    void wire();
};
} // namespace battery::ui
