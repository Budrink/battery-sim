#include "battery_native/contracts/datasheet_builder.hpp"
#include "battery_native/contracts/enclosure_medium.hpp"
#include "battery_native/contracts/enclosure_openings.hpp"
#include "battery_native/contracts/experiment_contract.hpp"
#include "battery_native/contracts/experiment_editing.hpp"
#include "battery_native/data/visual_frame.hpp"
#include "battery_native/render/renderer.hpp"
#include "battery_native/scenario_document.hpp"
#include "battery_native/thermal/thermal_mesh.hpp"
#include <emscripten/bind.h>
#include <emscripten/html5.h>
#include <nlohmann/json.hpp>
#include <zlib.h>
#include <algorithm>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
using nlohmann::json;

std::vector<std::uint8_t> zlib_decompress(const std::uint8_t* data, std::size_t size, std::size_t max_bytes) {
    z_stream zs{};
    if (inflateInit(&zs) != Z_OK)
        throw std::runtime_error("zlib inflateInit failed");
    zs.next_in = const_cast<Bytef*>(data);
    zs.avail_in = static_cast<uInt>(size);
    std::vector<std::uint8_t> out;
    std::uint8_t chunk[32768];
    int rc = Z_OK;
    while (rc == Z_OK) {
        zs.next_out = chunk;
        zs.avail_out = sizeof(chunk);
        rc = inflate(&zs, Z_NO_FLUSH);
        if (rc != Z_OK && rc != Z_STREAM_END) {
            inflateEnd(&zs);
            throw std::runtime_error("zlib decompression failed");
        }
        const std::size_t produced = sizeof(chunk) - zs.avail_out;
        if (out.size() + produced > max_bytes) {
            inflateEnd(&zs);
            throw std::runtime_error("decompressed frame exceeds size limit");
        }
        out.insert(out.end(), chunk, chunk + produced);
    }
    inflateEnd(&zs);
    return out;
}

battery::CellMode parse_mode(const std::string& m) {
    if (m == "runaway") return battery::CellMode::Runaway;
    if (m == "spent" || m == "destroyed") return battery::CellMode::Spent;
    return battery::CellMode::Healthy;
}

class WasmViewer {
  public:
    bool init(const std::string& canvas_selector) {
        EmscriptenWebGLContextAttributes attrs;
        emscripten_webgl_init_context_attributes(&attrs);
        attrs.majorVersion = 2;
        attrs.minorVersion = 0;
        attrs.alpha = false;
        attrs.depth = true;
        attrs.antialias = false;
        attrs.powerPreference = EM_WEBGL_POWER_PREFERENCE_HIGH_PERFORMANCE;
        ctx_ = emscripten_webgl_create_context(canvas_selector.c_str(), &attrs);
        if (ctx_ <= 0)
            return false;
        if (emscripten_webgl_make_context_current(ctx_) != EMSCRIPTEN_RESULT_SUCCESS)
            return false;
        return renderer_.init();
    }

    std::string loadScenario(const std::string& scenario_json_str) {
        try {
            const json doc = json::parse(scenario_json_str);
            const json compiled = doc.value("format", "") == "battery-sim.experiment"
                                      ? battery::compile_experiment(doc)
                                      : doc;
            auto next_scenario = battery::scenario_from_json(compiled);
            auto next_mesh = battery::build_thermal_mesh(next_scenario);
            auto next_geometry = battery::visual_geometry_from_json(compiled, next_scenario);

            battery::VisualFrame next_frame{};
            next_frame.time_s = 0.0;
            next_frame.cells.resize(next_scenario.cells.size());
            for (std::size_t i = 0; i < next_scenario.cells.size(); ++i) {
                next_frame.cells[i].temperature_k = next_scenario.cells[i].initial_temperature_k;
                next_frame.cells[i].min_temperature_k = next_scenario.cells[i].initial_temperature_k;
                next_frame.cells[i].max_temperature_k = next_scenario.cells[i].initial_temperature_k;
            }
            next_frame.interfaces.resize(next_scenario.interfaces.size());
            next_frame.process.gas.resize(next_scenario.gas_compartments.size());
            for (std::size_t i = 0; i < next_scenario.gas_compartments.size(); ++i) {
                next_frame.process.gas[i].temperature_k = next_scenario.gas_compartments[i].initial_temperature_k;
                next_frame.process.gas[i].mass_kg = next_scenario.gas_compartments[i].initial_mass_kg;
            }
            next_frame.process.channels.resize(next_scenario.gas_channels.size());
            next_frame.samples.resize(next_mesh.volumes.size());
            for (std::size_t i = 0; i < next_mesh.volumes.size(); ++i) {
                const auto obj = next_mesh.volumes[i].object;
                next_frame.samples[i] = {static_cast<float>(next_scenario.cells[obj].initial_temperature_k), 0.f, 0.f, 0.f};
            }

            scenario_ = std::move(next_scenario);
            mesh_ = std::move(next_mesh);
            geometry_ = std::move(next_geometry);
            frame_ = std::move(next_frame);
            frame_cache_.clear();
            active_frame_ = &frame_;
            has_scenario_ = true;

            // Initialize immersion medium & flow visuals directly from enclosure contract (parity with Desktop)
            const std::string cid = battery::primary_enclosure_id(doc);
            if (!cid.empty()) {
                const auto flow = battery::analyze_enclosure_flow(doc, cid);
                settings_.immersion_is_liquid = flow.medium.is_liquid();
                settings_.show_immersion_flow =
                    flow.medium.is_liquid() || (flow.forced_active && flow.effective_flow_l_min > 0.05);
                settings_.immersion_flow_l_min = flow.forced_active ? static_cast<float>(flow.effective_flow_l_min) : 0.f;
                settings_.immersion_tint_rgb = flow.medium.tint_rgb;
                settings_.immersion_flow_dir = {static_cast<float>(flow.flow_dir[0]),
                                                static_cast<float>(flow.flow_dir[1]),
                                                static_cast<float>(flow.flow_dir[2])};
                settings_.immersion_inlet_k = static_cast<float>(flow.inlet_temperature_k);
                settings_.immersion_outlet_k = static_cast<float>(flow.inlet_temperature_k + 2.5);
            } else {
                settings_.immersion_is_liquid = false;
                settings_.show_immersion_flow = false;
                settings_.immersion_flow_l_min = 0.f;
            }
            return "";
        } catch (const std::exception& e) {
            return e.what();
        }
    }

    bool setFrameFromCache(int frame_idx) {
        auto it = frame_cache_.find(frame_idx);
        if (it == frame_cache_.end())
            return false;
        active_frame_ = &it->second;
        return true;
    }

    std::string loadFrameCborZAt(int frame_idx, const emscripten::val& uint8_array) {
        if (setFrameFromCache(frame_idx))
            return "";
        const std::string err = loadFrameCborZ(uint8_array);
        if (!err.empty())
            return err;
        // Cap parsed VisualFrame cache at 256 frames to keep WASM heap bounded
        if (frame_cache_.size() >= 256)
            frame_cache_.erase(frame_cache_.begin());
        auto [it, _] = frame_cache_.insert_or_assign(frame_idx, frame_);
        active_frame_ = &it->second;
        return "";
    }

    std::string loadFrameCborZ(const emscripten::val& uint8_array) {
        if (!has_scenario_)
            return "Scenario not loaded";
        try {
            const auto len = uint8_array["byteLength"].as<std::size_t>();
            std::vector<std::uint8_t> compressed(len);
            if (len > 0) {
                emscripten::val mem_view{emscripten::typed_memory_view(len, compressed.data())};
                mem_view.call<void>("set", uint8_array);
            }
            const auto raw = zlib_decompress(compressed.data(), compressed.size(), 64u << 20);
            const json jf = json::from_cbor(raw);

            frame_.time_s = jf.value("time_s", 0.0);
            frame_.temperature_window_s = 1.0;
            frame_.temperature_coverage_s = 1.0;

            if (jf.contains("cells") && jf["cells"].is_array()) {
                const auto& jc = jf["cells"];
                const std::size_t n = std::min(jc.size(), frame_.cells.size());
                for (std::size_t i = 0; i < n; ++i) {
                    auto& c = frame_.cells[i];
                    c.temperature_k = jc[i].value("temperature_k", c.temperature_k);
                    c.min_temperature_k = jc[i].value("min_temperature_k", c.temperature_k);
                    c.max_temperature_k = jc[i].value("max_temperature_k", c.temperature_k);
                    c.damage = jc[i].value("damage", 0.0);
                    c.mode = parse_mode(jc[i].value("mode", "healthy"));
                    c.stored_energy_j = jc[i].value("stored_energy_j", 0.0);
                    c.chemical_energy_remaining_j = jc[i].value("chemical_energy_remaining_j", 0.0);
                }
            }

            if (jf.contains("gas") && jf["gas"].is_array()) {
                const auto& jg = jf["gas"];
                const std::size_t n = std::min(jg.size(), frame_.process.gas.size());
                for (std::size_t i = 0; i < n; ++i) {
                    auto& g = frame_.process.gas[i];
                    g.temperature_k = jg[i].value("temperature_k", g.temperature_k);
                    g.pressure_pa = jg[i].value("pressure_pa", 101325.0);
                    g.mass_kg = jg[i].value("mass_kg", g.mass_kg);
                    g.vapor_kg = jg[i].value("vapor_kg", 0.0);
                    g.oxidizer_kg = jg[i].value("oxidizer_kg", 0.0);
                    g.released_energy_j = jg[i].value("released_energy_j", 0.0);
                }
            }

            if (jf.contains("channels") && jf["channels"].is_array()) {
                const auto& jch = jf["channels"];
                const std::size_t n = std::min(jch.size(), frame_.process.channels.size());
                for (std::size_t i = 0; i < n; ++i) {
                    auto& ch = frame_.process.channels[i];
                    ch.open = jch[i].value("open", false);
                    ch.opening_fraction = jch[i].value("opening_fraction", ch.open ? 1.0 : 0.0);
                    ch.effective_area_m2 = jch[i].value("effective_area_m2", 0.0);
                    ch.max_thermal_damage = jch[i].value("max_thermal_damage", 0.0);
                    ch.mass_flow_kg_s = jch[i].value("mass_flow_kg_s", 0.0);
                    ch.transferred_kg = jch[i].value("transferred_kg", 0.0);
                }
            }

            // Lossless per-voxel thermal/damage samples (or fallback from cell states for older recordings)
            if (jf.contains("samples_f32") && jf["samples_f32"].is_binary()) {
                const auto& bin = jf["samples_f32"].get_binary();
                const std::size_t expected = mesh_.volumes.size() * 4 * sizeof(float);
                if (bin.size() == expected) {
                    frame_.samples.resize(mesh_.volumes.size());
                    std::memcpy(frame_.samples.data(), bin.data(), expected);
                }
            } else {
                frame_.samples.resize(mesh_.volumes.size());
                for (std::size_t i = 0; i < mesh_.volumes.size(); ++i) {
                    const auto obj = mesh_.volumes[i].object;
                    const auto& c = frame_.cells[obj];
                    frame_.samples[i] = {static_cast<float>(c.temperature_k),
                                         static_cast<float>(c.damage),
                                         c.mode == battery::CellMode::Spent ? 1.f : 0.f,
                                         0.f};
                }
            }

            frame_.process.fracture_pixels.clear();
            if (jf.contains("fracture_pixels") && jf["fracture_pixels"].is_array()) {
                for (const auto& px : jf["fracture_pixels"]) {
                    if (px.is_array() && px.size() >= 3) {
                        battery::FracturePixelObservation obs{};
                        obs.object = px[0].get<int>();
                        obs.local = px[1].get<int>();
                        obs.opening_fraction = px[2].get<double>();
                        frame_.process.fracture_pixels.push_back(obs);
                    }
                }
            }

            frame_.heaters.clear();
            if (jf.contains("heaters") && jf["heaters"].is_array()) {
                for (const auto& h : jf["heaters"]) {
                    battery::HeatingProtocolState st{};
                    st.stopped = h.value("stopped", false);
                    st.commanded_power_w = h.value("commanded_power_w", 0.0);
                    st.previous_temperature_k = h.value("previous_temperature_k", 298.15);
                    st.cutoff_time_s = h.value("cutoff_time_s", 0.0);
                    frame_.heaters.push_back(st);
                }
            }

            return "";
        } catch (const std::exception& e) {
            return e.what();
        }
    }

    void setCamera(float yaw, float pitch, float distance) {
        camera_.yaw = yaw;
        camera_.pitch = pitch;
        camera_.distance = distance;
    }

    void setVisualSettings(int field_layer, bool show_gas, bool show_combustion, bool show_ruptures,
                           bool show_enclosure, bool show_heaters, bool hot_gas_only, bool show_far_gas,
                           float gas_opacity, float enclosure_opacity, float temp_max_k, float cutaway_fraction) {
        settings_.field_layer = field_layer == 1 ? battery::FieldLayer::Degradation : battery::FieldLayer::Temperature;
        settings_.show_gas = show_gas;
        settings_.show_combustion = show_combustion;
        settings_.show_ruptures = show_ruptures;
        settings_.show_enclosure = show_enclosure;
        settings_.show_heaters = show_heaters;
        settings_.hot_gas_only = hot_gas_only;
        settings_.show_far_gas = show_far_gas;
        settings_.gas_opacity = gas_opacity;
        settings_.enclosure_opacity = enclosure_opacity;
        settings_.temperature_max_k = temp_max_k;
        settings_.cutaway_fraction = cutaway_fraction;
        settings_.battery_surface_opacity = 0.94f;
        settings_.show_interfaces = false;
    }

    void setTemperatureRange(float temp_min_k, float temp_max_k) {
        settings_.temperature_min_k = temp_min_k;
        settings_.temperature_max_k = std::max(temp_min_k + 1.f, temp_max_k);
    }

    // Pure visual frame synthesizer for server-computed lifecycle cycle records (no solver physics in WASM)
    std::string applyLifecycleCycle(double t_fluid_in_k, double t_fluid_out_k,
                                    const std::string& cell_ids_json,
                                    const std::string& cell_temps_c_json,
                                    const std::string& cell_soh_json,
                                    const std::string& culprit_id) {
        if (!has_scenario_)
            return "Scenario not loaded";
        try {
            const json j_ids = json::parse(cell_ids_json);
            const json j_t = json::parse(cell_temps_c_json);
            const json j_s = json::parse(cell_soh_json);
            std::unordered_map<std::string, std::pair<float, float>> state_by_id;
            const std::size_t n = std::min({j_ids.size(), j_t.size(), j_s.size()});
            for (std::size_t i = 0; i < n; ++i) {
                state_by_id[j_ids[i].get<std::string>()] = {j_t[i].get<float>(), j_s[i].get<float>()};
            }

            frame_.temperature_window_s = 1.0;
            frame_.temperature_coverage_s = 1.0;
            frame_.process.fracture_pixels.clear();
            frame_.process.channels.assign(scenario_.gas_channels.size(), battery::GasChannelState{});
            if (frame_.samples.size() != mesh_.volumes.size())
                frame_.samples.resize(mesh_.volumes.size(), {298.15f, 0.f, 0.f, 0.f});

            double x_min = 1e9, x_max = -1e9;
            for (const auto& sc : scenario_.cells) {
                if (sc.is_battery) {
                    x_min = std::min(x_min, sc.position_m.x);
                    x_max = std::max(x_max, sc.position_m.x);
                }
            }
            const float fin_k = static_cast<float>(t_fluid_in_k);
            const float fout_k = static_cast<float>(t_fluid_out_k);
            const float wall_k = 0.5f * (fin_k + fout_k);

            for (std::size_t obj = 0; obj < scenario_.cells.size(); ++obj) {
                const auto& sc = scenario_.cells[obj];
                const int begin = mesh_.object_offsets[obj];
                const int end = mesh_.object_offsets[obj + 1];
                const bool is_shell = !sc.shell_contents_id.empty();
                const std::string& lookup_id = is_shell ? sc.shell_contents_id : sc.id;
                auto it = state_by_id.find(lookup_id);
                float base_t_k = wall_k;
                float dmg = 0.f;
                const float fx = static_cast<float>(
                    std::clamp((sc.position_m.x - x_min) / std::max(1e-4, x_max - x_min), 0.0, 1.0));
                const float local_fluid_k = fin_k + fx * (fout_k - fin_k);

                if (it != state_by_id.end()) {
                    const float cell_t_k = 273.15f + it->second.first;
                    const float cell_soh = it->second.second;
                    base_t_k = is_shell ? (0.72f * cell_t_k + 0.28f * local_fluid_k) : cell_t_k;
                    // Map SOH 100% -> 0.0, 60% -> 1.0 so aging spread renders vividly on degradation palette
                    dmg = std::clamp((100.f - cell_soh) / 40.f, 0.f, 1.f);
                    frame_.cells[obj].temperature_k = base_t_k;
                    frame_.cells[obj].min_temperature_k = local_fluid_k;
                    frame_.cells[obj].max_temperature_k = base_t_k;
                    frame_.cells[obj].damage = dmg;
                    frame_.cells[obj].max_damage = dmg;
                    frame_.cells[obj].mode = (!culprit_id.empty() && lookup_id == culprit_id)
                                                 ? battery::CellMode::Runaway
                                                 : battery::CellMode::Healthy;
                } else {
                    base_t_k = local_fluid_k;
                    frame_.cells[obj].temperature_k = base_t_k;
                    frame_.cells[obj].min_temperature_k = base_t_k;
                    frame_.cells[obj].max_temperature_k = base_t_k;
                    frame_.cells[obj].damage = 0.f;
                    frame_.cells[obj].max_damage = 0.f;
                    frame_.cells[obj].mode = battery::CellMode::Healthy;
                }

                const double half_x = !sc.dimensions_m.empty() ? std::max(1e-4, 0.5 * sc.dimensions_m[0]) : 0.02;
                const double half_y = sc.dimensions_m.size() >= 2 ? std::max(1e-4, 0.5 * sc.dimensions_m[1]) : 0.02;
                const double half_z = sc.dimensions_m.size() >= 3 ? std::max(1e-4, 0.5 * sc.dimensions_m[2]) : 0.05;
                for (int v = begin; v < end; ++v) {
                    const auto& lc = mesh_.volumes[v].local_center_m;
                    float dt_local = 0.f;
                    if (it != state_by_id.end() && !is_shell) {
                        const float rx = static_cast<float>(std::clamp(std::abs(lc.x) / half_x, 0.0, 1.0));
                        const float ry = static_cast<float>(std::clamp(std::abs(lc.y) / half_y, 0.0, 1.0));
                        const float rz = static_cast<float>(std::clamp(lc.z / half_z, -1.0, 1.0));
                        const float r2 = 0.5f * (rx * rx + ry * ry);
                        dt_local = (1.f - r2) * std::max(0.8f, 0.08f * (base_t_k - fin_k)) + 0.5f * (rz + 1.f) * 1.2f;
                    }
                    frame_.samples[v] = {base_t_k + dt_local, dmg, 0.f, 0.f};
                }
            }

            for (std::size_t g = 0; g < scenario_.gas_compartments.size() && g < frame_.process.gas.size(); ++g) {
                const auto& gc = scenario_.gas_compartments[g];
                auto& gs = frame_.process.gas[g];
                if (gc.owner_cell >= 0 && gc.owner_cell < static_cast<int>(frame_.cells.size()))
                    gs.temperature_k = frame_.cells[gc.owner_cell].temperature_k;
                else
                    gs.temperature_k = wall_k;
            }
            settings_.immersion_inlet_k = fin_k;
            settings_.immersion_outlet_k = fout_k;
            frame_.time_s += 1.0; // advance sample cache key so GPU uploads updated per-cycle T/SOH texture
            active_frame_ = &frame_;
            return "";
        } catch (const std::exception& e) {
            return e.what();
        }
    }

    // Paints each cell by its normalized [0..1] ensemble failure/weakest hotspot score
    std::string applyHotspotScores(const std::string& cell_ids_json, const std::string& scores_json) {
        if (!has_scenario_)
            return "Scenario not loaded";
        try {
            const json j_ids = json::parse(cell_ids_json);
            const json j_sc = json::parse(scores_json);
            std::unordered_map<std::string, float> score_by_id;
            const std::size_t n = std::min(j_ids.size(), j_sc.size());
            for (std::size_t i = 0; i < n; ++i)
                score_by_id[j_ids[i].get<std::string>()] = std::clamp(j_sc[i].get<float>(), 0.f, 1.f);

            frame_.process.fracture_pixels.clear();
            if (frame_.samples.size() != mesh_.volumes.size())
                frame_.samples.resize(mesh_.volumes.size(), {298.15f, 0.f, 0.f, 0.f});
            const float lo_k = 273.15f;
            const float hi_k = 373.15f;
            settings_.temperature_min_k = lo_k;
            settings_.temperature_max_k = hi_k;

            for (std::size_t obj = 0; obj < scenario_.cells.size(); ++obj) {
                const auto& sc = scenario_.cells[obj];
                const int begin = mesh_.object_offsets[obj];
                const int end = mesh_.object_offsets[obj + 1];
                const std::string& lookup_id = !sc.shell_contents_id.empty() ? sc.shell_contents_id : sc.id;
                auto it = score_by_id.find(lookup_id);
                const float s = (it != score_by_id.end()) ? it->second : 0.f;
                const float mapped_k = lo_k + s * (hi_k - lo_k);
                frame_.cells[obj].temperature_k = mapped_k;
                frame_.cells[obj].min_temperature_k = mapped_k;
                frame_.cells[obj].max_temperature_k = mapped_k;
                frame_.cells[obj].damage = s;
                frame_.cells[obj].max_damage = s;
                frame_.cells[obj].mode = battery::CellMode::Healthy;
                for (int v = begin; v < end; ++v)
                    frame_.samples[v] = {mapped_k, s, 0.f, 0.f};
            }
            frame_.time_s += 1.0; // advance sample cache key so GPU uploads updated hotspot texture
            active_frame_ = &frame_;
            return "";
        } catch (const std::exception& e) {
            return e.what();
        }
    }

    void setSelectedCell(int idx) { selected_cell_ = idx; }

    void setSelectedCellById(const std::string& id) {
        selected_cell_ = -1;
        for (std::size_t i = 0; i < scenario_.cells.size(); ++i) {
            if (scenario_.cells[i].id == id) {
                selected_cell_ = static_cast<int>(i);
                return;
            }
        }
    }

    int pickCell(float x_px, float y_px, int width, int height) const {
        if (!has_scenario_)
            return -1;
        return renderer_.pick_cell(x_px, y_px, width, height, scenario_, camera_, &geometry_, &settings_, false);
    }

    std::string pickCellId(float x_px, float y_px, int width, int height) const {
        const int idx = pickCell(x_px, y_px, width, height);
        if (idx < 0 || idx >= static_cast<int>(scenario_.cells.size()))
            return "";
        const auto& c = scenario_.cells[idx];
        if (!c.shell_contents_id.empty())
            return c.shell_contents_id;
        return c.id;
    }

    emscripten::val pickHorizontalPlane(float x_px, float y_px, int width, int height, double z_m) const {
        emscripten::val res = emscripten::val::object();
        if (!has_scenario_) {
            res.set("ok", false);
            return res;
        }
        battery::Vec3 pt{};
        const bool ok = renderer_.pick_horizontal_plane(x_px, y_px, width, height, scenario_, camera_, z_m, pt);
        res.set("ok", ok);
        res.set("x", pt.x);
        res.set("y", pt.y);
        res.set("z", pt.z);
        return res;
    }

    void previewTranslateElement(const std::string& id, double dx, double dy, double dz) {
        if (!has_scenario_)
            return;
        for (std::size_t i = 0; i < scenario_.cells.size(); ++i) {
            if (scenario_.cells[i].id == id || scenario_.cells[i].shell_contents_id == id) {
                scenario_.cells[i].position_m.x += dx;
                scenario_.cells[i].position_m.y += dy;
                scenario_.cells[i].position_m.z += dz;
                if (i < geometry_.solid_proxies.size()) {
                    geometry_.solid_proxies[i].position_m.x += dx;
                    geometry_.solid_proxies[i].position_m.y += dy;
                    geometry_.solid_proxies[i].position_m.z += dz;
                }
            }
        }
    }

    emscripten::val pickCaseSurface(float x_px, float y_px, int width, int height) const {
        emscripten::val res = emscripten::val::object();
        if (!has_scenario_) {
            res.set("ok", false);
            return res;
        }
        battery::Vec3 pt{};
        const int idx = renderer_.pick_case_surface(x_px, y_px, width, height, scenario_, camera_, geometry_, pt);
        if (idx < 0 || idx >= static_cast<int>(scenario_.cells.size())) {
            res.set("ok", false);
            return res;
        }
        res.set("ok", true);
        res.set("wallId", scenario_.cells[idx].id);
        res.set("x", pt.x);
        res.set("y", pt.y);
        res.set("z", pt.z);
        return res;
    }

    emscripten::val setEnclosureJson(const std::string& doc_json, const std::string& case_id,
                                     const std::string& gas_id, const std::string& props_json) const {
        emscripten::val res = emscripten::val::object();
        try {
            const json doc = json::parse(doc_json);
            const json props = json::parse(props_json);
            const json updated = battery::set_enclosure(doc, case_id, gas_id, props);
            res.set("ok", true);
            res.set("json", updated.dump());
        } catch (const std::exception& e) {
            res.set("ok", false);
            res.set("error", std::string(e.what()));
        }
        return res;
    }

    emscripten::val setEnclosureOpeningsJson(const std::string& doc_json, const std::string& case_id,
                                             const std::string& openings_json) const {
        emscripten::val res = emscripten::val::object();
        try {
            const json doc = json::parse(doc_json);
            const json openings = json::parse(openings_json);
            const json updated = battery::set_enclosure_openings(doc, case_id, openings);
            res.set("ok", true);
            res.set("json", updated.dump());
        } catch (const std::exception& e) {
            res.set("ok", false);
            res.set("error", std::string(e.what()));
        }
        return res;
    }

    std::string getCavityMediumPresetsJson() const {
        return battery::cavity_medium_presets_json().dump();
    }

    emscripten::val analyzeEnclosureFlowJson(const std::string& doc_json, const std::string& case_id) const {
        emscripten::val res = emscripten::val::object();
        try {
            const json doc = json::parse(doc_json);
            const json analysis = battery::analyze_enclosure_flow_json(doc, case_id);
            res.set("ok", true);
            res.set("json", analysis.dump());
        } catch (const std::exception& e) {
            res.set("ok", false);
            res.set("error", std::string(e.what()));
        }
        return res;
    }

    emscripten::val setEnclosureMediumJson(const std::string& doc_json, const std::string& case_id,
                                           const std::string& medium_json) const {
        emscripten::val res = emscripten::val::object();
        try {
            const json doc = json::parse(doc_json);
            const json medium = json::parse(medium_json);
            const json updated = battery::set_enclosure_medium(doc, case_id, medium);
            res.set("ok", true);
            res.set("json", updated.dump());
        } catch (const std::exception& e) {
            res.set("ok", false);
            res.set("error", std::string(e.what()));
        }
        return res;
    }

    emscripten::val setEnclosureCirculationJson(const std::string& doc_json, const std::string& case_id,
                                                const std::string& circulation_json) const {
        emscripten::val res = emscripten::val::object();
        try {
            const json doc = json::parse(doc_json);
            const json circulation = json::parse(circulation_json);
            const json updated = battery::set_enclosure_circulation(doc, case_id, circulation);
            res.set("ok", true);
            res.set("json", updated.dump());
        } catch (const std::exception& e) {
            res.set("ok", false);
            res.set("error", std::string(e.what()));
        }
        return res;
    }

    emscripten::val addEnclosureFlowPairJson(const std::string& doc_json, const std::string& case_id,
                                             const std::string& axis, double diameter_m,
                                             bool enable_forced) const {
        emscripten::val res = emscripten::val::object();
        try {
            const json doc = json::parse(doc_json);
            const json updated =
                battery::add_enclosure_flow_pair(doc, case_id, axis, diameter_m, enable_forced);
            res.set("ok", true);
            res.set("json", updated.dump());
        } catch (const std::exception& e) {
            res.set("ok", false);
            res.set("error", std::string(e.what()));
        }
        return res;
    }

    emscripten::val buildBatteryFromDatasheetJson(const std::string& base_preset_json,
                                                  const std::string& datasheet_json) const {
        emscripten::val res = emscripten::val::object();
        try {
            const json base_preset = json::parse(base_preset_json);
            const json datasheet = json::parse(datasheet_json);
            const json out = battery::build_battery_from_datasheet_with_summary(base_preset, datasheet);
            res.set("ok", true);
            res.set("modelJson", out.at("model").dump());
            res.set("derivedJson", out.at("derived").dump());
        } catch (const std::exception& e) {
            res.set("ok", false);
            res.set("error", std::string(e.what()));
        }
        return res;
    }

    emscripten::val applyBatteryDatasheetJson(const std::string& doc_json, const std::string& base_preset_json,
                                              const std::string& datasheet_json, int model_index,
                                              const std::string& battery_id) const {
        emscripten::val res = emscripten::val::object();
        try {
            const json doc = json::parse(doc_json);
            const json base_preset = json::parse(base_preset_json);
            const json datasheet = json::parse(datasheet_json);
            const json built = battery::build_battery_from_datasheet_with_summary(base_preset, datasheet);
            const json updated = battery::apply_battery_model_preset(
                doc, built.at("model"), static_cast<std::size_t>(std::max(0, model_index)), battery_id);
            res.set("ok", true);
            res.set("json", updated.dump());
            res.set("derivedJson", built.at("derived").dump());
        } catch (const std::exception& e) {
            res.set("ok", false);
            res.set("error", std::string(e.what()));
        }
        return res;
    }

    std::string render(int width, int height, double animation_time_s) {
        if (!has_scenario_ || ctx_ <= 0 || width <= 0 || height <= 0)
            return "";
        try {
            emscripten_webgl_make_context_current(ctx_);
            const battery::VisualFrame& f = active_frame_ ? *active_frame_ : frame_;
            renderer_.render(width, height, scenario_, mesh_, f, geometry_, camera_, settings_,
                             selected_cell_, {}, animation_time_s);
            return "";
        } catch (const std::exception& e) {
            return e.what();
        }
    }

    void destroy() {
        if (ctx_ > 0) {
            emscripten_webgl_make_context_current(ctx_);
            renderer_.destroy();
            emscripten_webgl_destroy_context(ctx_);
            ctx_ = 0;
        }
    }

  private:
    EMSCRIPTEN_WEBGL_CONTEXT_HANDLE ctx_ = 0;
    battery::SceneRenderer renderer_;
    battery::Scenario scenario_;
    battery::ThermalMesh mesh_;
    battery::VisualGeometry geometry_;
    battery::VisualFrame frame_;
    std::unordered_map<int, battery::VisualFrame> frame_cache_;
    const battery::VisualFrame* active_frame_ = nullptr;
    battery::OrbitCamera camera_;
    battery::VisualSettings settings_;
    int selected_cell_ = 0;
    bool has_scenario_ = false;
};
} // namespace

EMSCRIPTEN_BINDINGS(tungar_renderer) {
    emscripten::class_<WasmViewer>("WasmViewer")
        .constructor<>()
        .function("init", &WasmViewer::init)
        .function("loadScenario", &WasmViewer::loadScenario)
        .function("setFrameFromCache", &WasmViewer::setFrameFromCache)
        .function("loadFrameCborZAt", &WasmViewer::loadFrameCborZAt)
        .function("loadFrameCborZ", &WasmViewer::loadFrameCborZ)
        .function("setCamera", &WasmViewer::setCamera)
        .function("setVisualSettings", &WasmViewer::setVisualSettings)
        .function("setTemperatureRange", &WasmViewer::setTemperatureRange)
        .function("applyLifecycleCycle", &WasmViewer::applyLifecycleCycle)
        .function("applyHotspotScores", &WasmViewer::applyHotspotScores)
        .function("setSelectedCell", &WasmViewer::setSelectedCell)
        .function("setSelectedCellById", &WasmViewer::setSelectedCellById)
        .function("pickCell", &WasmViewer::pickCell)
        .function("pickCellId", &WasmViewer::pickCellId)
        .function("pickHorizontalPlane", &WasmViewer::pickHorizontalPlane)
        .function("pickCaseSurface", &WasmViewer::pickCaseSurface)
        .function("setEnclosureJson", &WasmViewer::setEnclosureJson)
        .function("setEnclosureOpeningsJson", &WasmViewer::setEnclosureOpeningsJson)
        .function("getCavityMediumPresetsJson", &WasmViewer::getCavityMediumPresetsJson)
        .function("analyzeEnclosureFlowJson", &WasmViewer::analyzeEnclosureFlowJson)
        .function("setEnclosureMediumJson", &WasmViewer::setEnclosureMediumJson)
        .function("setEnclosureCirculationJson", &WasmViewer::setEnclosureCirculationJson)
        .function("addEnclosureFlowPairJson", &WasmViewer::addEnclosureFlowPairJson)
        .function("buildBatteryFromDatasheetJson", &WasmViewer::buildBatteryFromDatasheetJson)
        .function("applyBatteryDatasheetJson", &WasmViewer::applyBatteryDatasheetJson)
        .function("previewTranslateElement", &WasmViewer::previewTranslateElement)
        .function("render", &WasmViewer::render)
        .function("destroy", &WasmViewer::destroy);
}
