#include "battery_job/job.hpp"
#include "battery_native/chemistry/conversion.hpp"
#include "battery_native/electrical/charge_aging.hpp"
#include "battery_native/geometry/control_volume_geometry.hpp"
#include "battery_native/io/checkpoint_io.hpp"
#include "battery_native/simulation/simulation.hpp"
#include "artifacts.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace battery::job {
namespace {
using nlohmann::json;
using Clock = std::chrono::steady_clock;

struct PreflightMetrics {
    std::uint64_t battery_cells = 0;
    std::uint64_t total_objects = 0;
    std::uint64_t grid_voxels = 0;
    double duration_s = 0.;
};

PreflightMetrics compute_preflight(const Scenario& scenario) {
    PreflightMetrics m;
    m.total_objects = scenario.cells.size();
    m.duration_s = scenario.settings.duration_s;
    std::uint64_t voxels = scenario.gas_compartments.size();
    for (const auto& c : scenario.cells) {
        if (c.is_battery)
            ++m.battery_cells;
        if (c.control_volumes) {
            voxels += c.control_volumes->volumes.size();
        } else {
            const auto d0 = static_cast<std::uint64_t>(std::max(1, c.thermal_divisions[0]));
            const auto d1 = static_cast<std::uint64_t>(std::max(1, c.thermal_divisions[1]));
            const auto d2 = static_cast<std::uint64_t>(std::max(1, c.thermal_divisions[2]));
            voxels += d0 * d1 * d2;
        }
    }
    m.grid_voxels = voxels;
    return m;
}

void enforce_preflight_limits(const Request& request, const Scenario& scenario, const PreflightMetrics& m) {
    if (!std::isfinite(scenario.settings.duration_s) || scenario.settings.duration_s <= 0. ||
        !std::isfinite(scenario.settings.max_dt_s) || scenario.settings.max_dt_s <= 0. ||
        !std::isfinite(scenario.settings.output_interval_s) || scenario.settings.output_interval_s <= 0.)
        throw std::invalid_argument("Invalid scenario time settings");
    if (request.max_cells > 0 && m.battery_cells > request.max_cells)
        throw std::invalid_argument("Scenario battery count exceeds limits.max_cells");
    const double effective_duration = request.mode == "mixed_lifecycle_to_3d"
                                          ? request.lifecycle.max_runaway_window_s
                                          : scenario.settings.duration_s;
    if (request.max_duration_s > 0. && effective_duration > request.max_duration_s)
        throw std::invalid_argument("Scenario duration exceeds limits.max_duration_s");
    if (request.max_grid_voxels > 0 && m.grid_voxels > request.max_grid_voxels)
        throw std::invalid_argument("Scenario voxel count exceeds limits.max_grid_voxels");
}

json build_scene_json(const Scenario& scenario) {
    std::vector<bool> is_heater(scenario.cells.size(), false);
    for (const auto& hp : scenario.heating_protocols) {
        if (hp.heater_object >= 0 && static_cast<std::size_t>(hp.heater_object) < is_heater.size())
            is_heater[static_cast<std::size_t>(hp.heater_object)] = true;
    }
    for (const auto& iface : scenario.interfaces) {
        if (iface.lumped_heater) {
            if (iface.cell_a < is_heater.size() && !scenario.cells[iface.cell_a].is_battery)
                is_heater[iface.cell_a] = true;
            if (iface.cell_b < is_heater.size() && !scenario.cells[iface.cell_b].is_battery)
                is_heater[iface.cell_b] = true;
        }
    }
    json cells = json::array();
    for (std::size_t i = 0; i < scenario.cells.size(); ++i) {
        const auto& c = scenario.cells[i];
        const char* role = c.is_battery                   ? "battery"
                           : !c.shell_contents_id.empty() ? "shell"
                           : is_heater[i]                 ? "heater"
                                                          : "solid";
        cells.push_back({{"id", c.id},
                         {"role", role},
                         {"is_battery", c.is_battery},
                         {"material_id", c.material_id},
                         {"shape", name(c.shape)},
                         {"position_m", {c.position_m.x, c.position_m.y, c.position_m.z}},
                         {"dimensions_m", c.dimensions_m},
                         {"orientation_xyzw", c.orientation_xyzw},
                         {"initial_temperature_k", c.initial_temperature_k},
                         {"shell_contents_id", c.shell_contents_id}});
    }
    json gas = json::array();
    for (const auto& g : scenario.gas_compartments) {
        gas.push_back({{"id", g.id}, {"owner_cell", g.owner_cell}, {"volume_m3", g.volume_m3}});
    }
    json channels = json::array();
    for (const auto& ch : scenario.gas_channels) {
        channels.push_back({{"id", ch.id},
                            {"from", ch.from},
                            {"to", ch.to},
                            {"area_m2", ch.area_m2},
                            {"rupture", ch.rupture},
                            {"opening_pressure_pa", ch.opening_pressure_pa}});
    }
    return {{"format", "tungar-scene-v1"},
            {"schema_version", schema_version},
            {"cells", cells},
            {"gas_compartments", gas},
            {"gas_channels", channels}};
}

json cell_snapshot(const Simulation& sim) {
    json cells = json::array();
    for (std::size_t i = 0; i < sim.cells().size(); ++i) {
        const auto& c = sim.cells()[i];
        cells.push_back({{"id", sim.scenario().cells[i].id},
                         {"temperature_k", c.temperature_k},
                         {"temperature_mean_1s_k", sim.cell_temperature_observation().mean_k().at(i)},
                         {"damage", c.damage},
                         {"mode", name(c.mode)},
                         {"stored_energy_j", c.stored_energy_j},
                         {"chemical_energy_remaining_j", c.chemical_energy_remaining_j}});
    }
    json gas = json::array();
    const auto& means = sim.gas_temperature_observation().mean_k();
    for (std::size_t i = 0; i < means.size(); ++i)
        gas.push_back({{"id", sim.scenario().gas_compartments[i].id}, {"temperature_mean_1s_k", means[i]}});
    return {{"schema_version", schema_version},
            {"time_s", sim.time_s()},
            {"cells", cells},
            {"gas_temperature_observations", gas},
            {"temperature_observation",
             {{"window_s", 1.},
              {"coverage_s", sim.cell_temperature_observation().coverage_s()},
              {"method", "trailing_boxcar_piecewise_linear"}}}};
}

json recording_frame(const Simulation& sim) {
    const auto electrical = sim.electrical_states();
    const auto diag = sim.process_diagnostics();
    json cells = json::array();
    for (std::size_t i = 0; i < sim.cells().size(); ++i) {
        const auto& c = sim.cells()[i];
        json entry = {{"id", sim.scenario().cells[i].id},
                      {"temperature_k", c.temperature_k},
                      {"temperature_mean_1s_k", sim.cell_temperature_observation().mean_k().at(i)},
                      {"min_temperature_k", c.min_temperature_k},
                      {"max_temperature_k", c.max_temperature_k},
                      {"damage", c.damage},
                      {"mode", name(c.mode)},
                      {"stored_energy_j", c.stored_energy_j},
                      {"chemical_energy_remaining_j", c.chemical_energy_remaining_j},
                      {"released_energy_j", c.released_energy_j},
                      {"joule_energy_j", c.joule_energy_j},
                      {"vent_heat_out_j", c.vent_heat_out_j}};
        if (i < electrical.size()) {
            const auto& e = electrical[i];
            entry["electrical"] = {{"current_a", e.current_a},
                                   {"resistance_ohm", e.resistance_ohm},
                                   {"ohmic_drop_v", e.ohmic_drop_v},
                                   {"power_w", e.power_w},
                                   {"coulomb_soc", e.coulomb_soc}};
        }
        cells.push_back(std::move(entry));
    }
    json gas = json::array();
    for (std::size_t i = 0; i < diag.gas.size() && i < sim.scenario().gas_compartments.size(); ++i) {
        const auto& g = diag.gas[i];
        gas.push_back({{"id", sim.scenario().gas_compartments[i].id},
                       {"temperature_k", g.temperature_k},
                       {"pressure_pa", g.pressure_pa},
                       {"mass_kg", g.mass_kg},
                       {"vapor_kg", g.vapor_kg},
                       {"oxidizer_kg", g.oxidizer_kg},
                       {"released_energy_j", g.released_energy_j}});
    }
    json channels = json::array();
    for (std::size_t i = 0; i < diag.channels.size() && i < sim.scenario().gas_channels.size(); ++i) {
        const auto& ch = diag.channels[i];
        channels.push_back({{"id", sim.scenario().gas_channels[i].id},
                            {"open", ch.open},
                            {"opening_fraction", ch.opening_fraction},
                            {"effective_area_m2", ch.effective_area_m2},
                            {"max_thermal_damage", ch.max_thermal_damage},
                            {"mass_flow_kg_s", ch.mass_flow_kg_s},
                            {"transferred_kg", ch.transferred_kg}});
    }
    // Lossless per-voxel thermal/damage field packed as binary float32[4] (T, deg, spent, 0)
    const auto& field = sim.thermal_states();
    const auto& mesh = sim.thermal_mesh();
    const auto& sc = sim.scenario();
    std::vector<std::uint8_t> samples_bytes(field.size() * 4 * sizeof(float));
    auto* sample_floats = reinterpret_cast<float*>(samples_bytes.data());
    for (std::size_t i = 0; i < field.size(); ++i) {
        const auto& v = field[i];
        const double aging = sc.cells[mesh.volumes[i].object].aging_fraction;
        sample_floats[i * 4 + 0] = static_cast<float>(v.temperature_k);
        sample_floats[i * 4 + 1] = static_cast<float>(1.0 - (1.0 - aging) * (1.0 - v.damage));
        sample_floats[i * 4 + 2] = v.mode == CellMode::Spent ? 1.0f : 0.0f;
        sample_floats[i * 4 + 3] = 0.0f;
    }
    // Sparse fracture pixel observations (shell cracks & rupture openings)
    json fracture_pixels = json::array();
    for (const auto& px : diag.fracture_pixels) {
        if (px.opening_fraction > 0.) {
            fracture_pixels.push_back(json::array({px.object, px.local, px.opening_fraction}));
        }
    }
    // Committed heater controller states
    json heaters = json::array();
    for (const auto& h : sim.heating_protocol_states()) {
        heaters.push_back({{"stopped", h.stopped},
                           {"commanded_power_w", h.commanded_power_w},
                           {"previous_temperature_k", h.previous_temperature_k},
                           {"cutoff_time_s", h.cutoff_time_s}});
    }
    return {{"time_s", sim.time_s()},
            {"cells", cells},
            {"gas", gas},
            {"channels", channels},
            {"samples_f32", json::binary(std::move(samples_bytes))},
            {"fracture_pixels", fracture_pixels},
            {"heaters", heaters}};
}

class TrajectoryWriter {
  public:
    explicit TrajectoryWriter(const std::filesystem::path& output_dir)
        : index_path_(output_dir / "trajectory.index.json") {
        stream_.exceptions(std::ios::failbit | std::ios::badbit);
        stream_.open(output_dir / "trajectory.cbor.z", std::ios::binary | std::ios::trunc);
        offsets_.push_back(0);
    }
    void append(const Simulation& sim) {
        const auto cbor = json::to_cbor(recording_frame(sim));
        const auto compressed = zlib_compress(cbor);
        stream_.write(reinterpret_cast<const char*>(compressed.data()),
                      static_cast<std::streamsize>(compressed.size()));
        times_.push_back(sim.time_s());
        offsets_.push_back(offsets_.back() + compressed.size());
    }
    void finish() {
        stream_.close();
        atomic_json(index_path_, {{"format", "tungar-trajectory-v1"},
                                  {"schema_version", schema_version},
                                  {"codec", "cbor-zlib"},
                                  {"time_s", times_},
                                  {"offsets", offsets_}});
    }

  private:
    std::filesystem::path index_path_;
    std::ofstream stream_;
    std::vector<double> times_;
    std::vector<std::uint64_t> offsets_;
};

json expectations(const Simulation& sim) {
    const auto& scenario = sim.scenario();
    json checks = json::object();
    if (scenario.has_expected_propagation)
        checks["propagation_matches"] = sim.propagated() == scenario.expected_propagation;
    if (!scenario.expected_runaway_order.empty()) {
        std::vector<std::string> actual;
        for (auto i : sim.runaway_order())
            actual.push_back(scenario.cells[i].id);
        checks["runaway_order_matches"] = actual == scenario.expected_runaway_order;
    }
    bool passed = true;
    for (const auto& value : checks)
        passed &= value.get<bool>();
    return {{"status", !sim.finished()  ? "not_evaluated"
                       : checks.empty() ? "not_requested"
                       : passed         ? "passed"
                                        : "failed"},
            {"checks", checks}};
}

void save_restart(const std::filesystem::path& dir, const Request& request, const Simulation& sim,
                  const std::string& contract, std::size_t number) {
    const std::string file = "checkpoint-" + std::to_string(number) + ".bin";
    const auto bytes = sim.save_checkpoint(contract);
    atomic_write(dir / file, bytes);
    // Publish pointer AFTER the immutable payload. An interrupted write leaves
    // the previous checkpoint.json usable, rather than a mismatched pair.
    atomic_json(dir / "checkpoint.json", {{"schema_version", schema_version},
                                          {"build_id", build_id()},
                                          {"job_id", request.job_id},
                                          {"attempt_id", request.attempt_id},
                                          {"time_s", sim.time_s()},
                                          {"state_file", file},
                                          {"checksum_fnv1a64", checksum(bytes)}});
}

std::string read_restart(const Request& request, const std::string& contract) {
    const auto metadata = read_json(request.restart_from);
    if (metadata.at("schema_version") != schema_version || metadata.at("build_id") != build_id())
        throw std::invalid_argument("Checkpoint schema/build mismatch");
    const auto file = std::filesystem::path(metadata.at("state_file").get<std::string>());
    if (file.empty() || file != file.filename() || file == "." || file == "..")
        throw std::invalid_argument("Checkpoint state_file must be a basename");
    const auto bytes = read_bytes(request.restart_from.parent_path() / file, 4ULL * 1024 * 1024 * 1024);
    if (metadata.at("checksum_fnv1a64") != checksum(bytes))
        throw std::invalid_argument("Checkpoint checksum mismatch");
    checkpoint::Reader reader(bytes);
    const auto version = reader.text();
    if ((version != "battery-simulation-v1" && version != "battery-simulation-v2") || reader.text() != contract)
        throw std::invalid_argument("Checkpoint physics/topology contract mismatch");
    return bytes;
}

double eval_scalar_table(const ScalarTable& t, double x) {
    if (t.count <= 0)
        return 0.;
    if (x <= t.temperature_k[0])
        return t.value[0];
    if (x >= t.temperature_k[t.count - 1])
        return t.value[t.count - 1];
    for (int i = 1; i < t.count; ++i) {
        if (x <= t.temperature_k[i]) {
            const double span = t.temperature_k[i] - t.temperature_k[i - 1];
            const double f = span > 0. ? (x - t.temperature_k[i - 1]) / span : 0.;
            return t.value[i - 1] + f * (t.value[i] - t.value[i - 1]);
        }
    }
    return t.value[t.count - 1];
}

struct LifecycleResult {
    bool triggered = false;
    std::uint64_t cycles_completed = 0;
    std::uint64_t triggered_at_cycle = 0;
    std::size_t trigger_cell_index = 0;
    std::string trigger_cell_id;
    std::string trigger_reason;
    double peak_cycle_temperature_k = 0.;
};

LifecycleResult run_lifecycle_phase(Scenario& scenario, const LifecycleConfig& lc,
                                    const std::filesystem::path& output_dir,
                                    const std::function<bool()>& stop) {
    struct CellCycleState {
        std::size_t index = 0;
        double h = 1.;
        double d1 = 0.;
        double hazard = 0.;
        double threshold = 1.;
        double ambient_k = 298.15;
        double h_loss_w_k = 0.05;
        double temp_k = 298.15;
    };
    std::vector<CellCycleState> states;
    for (std::size_t i = 0; i < scenario.cells.size(); ++i) {
        const auto& c = scenario.cells[i];
        if (!c.is_battery)
            continue;
        CellCycleState st;
        st.index = i;
        const double d_init = std::clamp(c.initial_damage + c.aging_fraction + c.conversion.initial_precursor_fraction, 0., 1.);
        st.d1 = d_init;
        st.h = std::max(0., 1. - d_init);
        st.threshold = internal_short_threshold(internal_short_cell_key(c.id, c.conversion.internal_short_seed));
        st.ambient_k = lc.ambient_temperature_k > 0. ? lc.ambient_temperature_k : c.initial_temperature_k;
        st.temp_k = st.ambient_k;
        double g_amb = 0.;
        for (const auto& b : scenario.boundaries) {
            if (b.cell_index == i)
                g_amb += b.conductance_w_per_k;
        }
        st.h_loss_w_k = lc.heat_transfer_w_per_k > 0. ? lc.heat_transfer_w_per_k : (g_amb > 0. ? g_amb : 0.05);
        states.push_back(st);
    }

    std::ofstream cycles_out;
    cycles_out.exceptions(std::ios::failbit | std::ios::badbit);
    cycles_out.open(output_dir / "cycles.ndjson");

    LifecycleResult res;
    const double dt = lc.cycle_duration_s;
    for (std::uint64_t cycle = 1; cycle <= lc.max_cycles; ++cycle) {
        if (stop && stop())
            break;
        double cycle_max_t = 0.;
        double min_soh = 1.;
        double max_hazard_ratio = 0.;
        for (auto& st : states) {
            const auto& c = scenario.cells[st.index];
            const auto& conv = c.conversion;
            const auto& elec = c.electrical;
            const double i_chg = lc.charge_current_a > 0.
                                     ? lc.charge_current_a
                                     : (elec.enabled && elec.current_a > 0.
                                            ? elec.current_a
                                            : (elec.nominal_capacity_coulomb > 0.
                                                   ? elec.nominal_capacity_coulomb / 3600.
                                                   : 0.));
            const double i_dis = lc.discharge_current_a > 0. ? lc.discharge_current_a : i_chg;
            const double i_rms_sq = 0.5 * (i_chg * i_chg + i_dis * i_dis);

            double r_eff = elec.enabled ? elec.resistance_ohm : 0.;
            if (elec.enabled) {
                const double log_t = elec.temperature_log_response.count > 0
                                         ? eval_scalar_table(elec.temperature_log_response, st.temp_k)
                                         : elec.temperature_log_slope_per_k * (st.temp_k - elec.reference_temperature_k);
                const double cond_factor = std::max(1e-3, (1. - st.d1) + st.d1 * elec.product_conductivity_ratio);
                r_eff = std::clamp(elec.resistance_ohm * std::exp(log_t) / cond_factor,
                                   elec.min_resistance_ohm, elec.max_resistance_ohm);
            }
            const double q_joule = i_rms_sq * r_eff;
            const double t_ss = st.ambient_k + q_joule / std::max(1e-6, st.h_loss_w_k);
            const double tau = std::max(1., c.heat_capacity_j_per_k / std::max(1e-6, st.h_loss_w_k));
            const int substeps = (t_ss > 350. || st.temp_k > 350.) ? std::clamp(static_cast<int>(std::ceil(dt / 30.)), 1, 120) : 1;
            const double sub_dt = dt / static_cast<double>(substeps);
            for (int sub = 0; sub < substeps; ++sub) {
                st.temp_k = t_ss + (st.temp_k - t_ss) * std::exp(-sub_dt / tau);
                cycle_max_t = std::max(cycle_max_t, st.temp_k);

                const double d_prev = st.d1;
                const double h_prev = st.h;
                double r_total = 0.;
                if (conv.enabled) {
                    const double r_th = degradation_rate(conv, st.temp_k);
                    const double r_chg = charge_degradation_rate(conv, elec, 0.5 * i_chg);
                    r_total = r_th + r_chg;
                    const double h_next = h_prev * std::exp(-r_total * sub_dt);
                    st.d1 = std::min(1., d_prev + (h_prev - h_next));
                    st.h = h_next;
                    if (conv.internal_short_enabled) {
                        st.hazard += internal_short_exposure(conv, d_prev, h_prev, r_total, sub_dt);
                        max_hazard_ratio = std::max(max_hazard_ratio, st.hazard / std::max(1e-12, st.threshold));
                    }
                }
                if (conv.enabled && conv.internal_short_enabled && st.hazard >= st.threshold) {
                    res.triggered = true;
                    res.triggered_at_cycle = cycle;
                    res.trigger_cell_index = st.index;
                    res.trigger_cell_id = c.id;
                    res.trigger_reason = "internal_short";
                    break;
                }
                if (conv.enabled && conv.mass_kg > 0. && conv.net_heat_j_per_kg > 0.) {
                    const double k2 = completion_rate(conv, st.temp_k);
                    const double reactive_mass = conv.mass_kg * std::max(st.d1, conv.initial_precursor_fraction);
                    const double q_chem = k2 * reactive_mass * conv.net_heat_j_per_kg;
                    const double q_cool_margin = st.h_loss_w_k * std::max(10., st.temp_k - st.ambient_k);
                    if (q_chem > q_cool_margin) {
                        res.triggered = true;
                        res.triggered_at_cycle = cycle;
                        res.trigger_cell_index = st.index;
                        res.trigger_cell_id = c.id;
                        res.trigger_reason = "thermal_self_heat";
                        break;
                    }
                }
            }
            min_soh = std::min(min_soh, st.h);
            if (res.triggered)
                break;
        }
        res.cycles_completed = cycle;
        res.peak_cycle_temperature_k = std::max(res.peak_cycle_temperature_k, cycle_max_t);
        cycles_out << json({{"cycle", cycle},
                            {"min_soh", min_soh},
                            {"max_temperature_k", cycle_max_t},
                            {"max_short_hazard_ratio", max_hazard_ratio},
                            {"triggered", res.triggered}})
                          .dump()
                   << '\n';
        if (res.triggered)
            break;
    }
    cycles_out.close();

    if (res.triggered) {
        for (const auto& st : states) {
            auto& c = scenario.cells[st.index];
            c.initial_temperature_k = std::max(c.initial_temperature_k, st.temp_k);
            c.initial_temperature_field_k.clear();
            for (auto& panel : scenario.cells) {
                if (!panel.is_battery && panel.shell_contents_id == c.id) {
                    panel.initial_temperature_k = std::max(panel.initial_temperature_k, c.initial_temperature_k);
                    panel.initial_temperature_field_k.clear();
                }
            }
            for (auto& g : scenario.gas_compartments) {
                if (g.owner_cell == static_cast<int>(st.index) || g.thermal_cell == static_cast<int>(st.index))
                    g.initial_temperature_k = c.initial_temperature_k;
            }
            if (c.conversion.enabled) {
                const double max_precursor = std::max(0., 1. - c.conversion.initial_charged_fraction);
                c.conversion.initial_precursor_fraction =
                    std::min(max_precursor, std::max(c.conversion.initial_precursor_fraction, st.d1));
            }
        }
    }
    return res;
}
} // namespace

int dump_catalog(std::ostream& out) {
    try {
        std::vector<std::filesystem::path> candidates;
        if (const char* env_dir = std::getenv("TUNGAR_CATALOG_DIR"); env_dir && *env_dir)
            candidates.emplace_back(std::filesystem::path(env_dir) / "catalog.json");
        candidates.emplace_back("/usr/local/share/tungar/catalog/catalog.json");
        candidates.emplace_back("examples/contracts/batteries/catalog.json");
        for (const auto& p : candidates) {
            if (std::filesystem::is_regular_file(p)) {
                auto catalog = read_json(p, 4 * 1024 * 1024);
                catalog["build_id"] = build_id();
                catalog["schema_version"] = schema_version;
                out << catalog.dump(2) << '\n' << std::flush;
                return 0;
            }
        }
        out << json({{"schema_version", schema_version},
                     {"status", "failed"},
                     {"error", "Battery catalog not found"},
                     {"build_id", build_id()},
                     {"exit_code", 1}})
                   .dump()
            << '\n'
            << std::flush;
        return 1;
    } catch (const std::exception& e) {
        out << json({{"schema_version", schema_version},
                     {"status", "failed"},
                     {"error", e.what()},
                     {"build_id", build_id()},
                     {"exit_code", 1}})
                   .dump()
            << '\n'
            << std::flush;
        return 1;
    }
}

int validate_only(const std::filesystem::path& request_path, std::ostream& events) {
    const auto started = Clock::now();
    auto elapsed = [&] { return std::chrono::duration<double>(Clock::now() - started).count(); };
    json identity = {{"schema_version", schema_version}, {"job_id", nullptr}, {"attempt_id", nullptr}};
    std::string stage = "validation";
    try {
        const auto input = read_json(request_path, 1024 * 1024);
        const auto request = parse_request(input, std::filesystem::absolute(request_path).parent_path());
        identity["job_id"] = request.job_id;
        identity["attempt_id"] = request.attempt_id;
        const auto scenario_json = read_json(request.scenario_path);
        if (!scenario_json.is_object())
            throw std::invalid_argument("Scenario must be an object");
        auto scenario = load_run(request.scenario_path.string(), request.run);
        const auto metrics = compute_preflight(scenario);
        enforce_preflight_limits(request, scenario, metrics);
        json out = identity;
        out.update({{"type", "terminal"},
                    {"sequence", 0},
                    {"wall_s", elapsed()},
                    {"status", "valid"},
                    {"mode", request.mode},
                    {"build_id", build_id()},
                    {"exit_code", 0},
                    {"preflight",
                     {{"battery_cells", metrics.battery_cells},
                      {"total_objects", metrics.total_objects},
                      {"grid_voxels", metrics.grid_voxels},
                      {"duration_s", metrics.duration_s}}}});
        events << out.dump() << '\n' << std::flush;
        return 0;
    } catch (const std::exception& e) {
        const bool io_failure = dynamic_cast<const std::ios_base::failure*>(&e) ||
                                dynamic_cast<const std::filesystem::filesystem_error*>(&e);
        const int code = io_failure ? 1 : 2;
        json out = identity;
        out.update({{"type", "terminal"},
                    {"sequence", 0},
                    {"wall_s", elapsed()},
                    {"status", io_failure ? "failed" : "invalid_request"},
                    {"stage", stage},
                    {"error", e.what()},
                    {"exit_code", code},
                    {"build_id", build_id()}});
        events << out.dump() << '\n' << std::flush;
        return code;
    }
}

int execute(const std::filesystem::path& request_path, const std::filesystem::path& output_directory,
            std::ostream& events, const std::function<bool()>& stop) {
    const auto started = Clock::now();
    auto elapsed = [&] { return std::chrono::duration<double>(Clock::now() - started).count(); };
    json identity = {{"schema_version", schema_version}, {"job_id", nullptr}, {"attempt_id", nullptr}};
    std::uint64_t sequence = 0;
    auto emit = [&](json message) {
        message.update(identity);
        message["sequence"] = sequence++;
        message["wall_s"] = elapsed();
        events << message.dump() << '\n' << std::flush;
        if (!events)
            throw std::runtime_error("Cannot write worker event stream");
    };
    bool owns_output = false;
    json last_confirmed_time = nullptr;
    std::string stage = "output";
    try {
        // Never reuse a directory, even for the same job/attempt. The queue owns
        // deduplication; the worker cannot silently overwrite a previous result.
        if (!std::filesystem::exists(output_directory) && !std::filesystem::is_symlink(output_directory))
            owns_output = std::filesystem::create_directory(output_directory);
        if (!owns_output) {
            emit({{"type", "terminal"},
                  {"status", "rejected"},
                  {"reason", "output_exists"},
                  {"exit_code", 3}});
            return 3;
        }
        stage = "validation";
        const auto input = read_json(request_path, 1024 * 1024);
        const auto request = parse_request(input, std::filesystem::absolute(request_path).parent_path());
        identity["job_id"] = request.job_id;
        identity["attempt_id"] = request.attempt_id;
        const auto scenario_json = read_json(request.scenario_path);
        if (!scenario_json.is_object())
            throw std::invalid_argument("Scenario must be an object");
        const auto contract = physics_contract(request, scenario_json);
        atomic_json(output_directory / "request.json", input);
        atomic_json(output_directory / "effective-request.json", effective_request(request));
        atomic_json(output_directory / "scenario.json", scenario_json);
        auto scenario = load_run((output_directory / "scenario.json").string(), request.run);
        const auto preflight = compute_preflight(scenario);
        enforce_preflight_limits(request, scenario, preflight);
        atomic_json(output_directory / "scene.json", build_scene_json(scenario));
        atomic_json(output_directory / "provenance.json",
                    {{"schema_version", schema_version},
                     {"build_id", build_id()},
                     {"mode", request.mode},
                     {"scenario_checksum_fnv1a64", checksum(scenario_json.dump())},
                     {"physics_contract", json::parse(contract)},
                     {"checkpoint_portability", "compatible build only; not a public interchange format"}});

        LifecycleResult lifecycle_res;
        if (request.mode == "mixed_lifecycle_to_3d") {
            stage = "lifecycle";
            emit({{"type", "started"},
                  {"status", "running"},
                  {"mode", request.mode},
                  {"build_id", build_id()},
                  {"started_at_s", 0.}});
            lifecycle_res = run_lifecycle_phase(scenario, request.lifecycle, output_directory, stop);
            if (!lifecycle_res.triggered) {
                const bool was_cancelled = stop && stop();
                const std::string status = was_cancelled ? "cancelled" : "completed";
                const std::string reason = was_cancelled ? "cancel_requested" : "cycles_completed";
                const int exit_code = was_cancelled ? 130 : 0;
                json result = identity;
                result.update({{"status", status},
                               {"reason", reason},
                               {"mode", request.mode},
                               {"exit_code", exit_code},
                               {"build_id", build_id()},
                               {"wall_s", elapsed()},
                               {"runaway_triggered", false},
                               {"safety_outcome", was_cancelled ? "cancelled" : "safe_no_trigger"},
                               {"lifecycle",
                                {{"cycles_completed", lifecycle_res.cycles_completed},
                                 {"max_cycles", request.lifecycle.max_cycles},
                                 {"peak_cycle_temperature_k", lifecycle_res.peak_cycle_temperature_k}}},
                               {"artifacts",
                                {{"scene", "scene.json"},
                                 {"cycles", "cycles.ndjson"},
                                 {"provenance", "provenance.json"}}}});
                atomic_json(output_directory / "result.json", result);
                try {
                    emit({{"type", "terminal"},
                          {"status", status},
                          {"reason", reason},
                          {"result", "result.json"},
                          {"exit_code", exit_code}});
                } catch (...) {
                }
                return exit_code;
            }
            // Escalate to 3D CUDA solver with extended cap so rising T is never falsely declared safe.
            scenario.settings.duration_s = request.lifecycle.max_runaway_window_s;
            emit({{"type", "lifecycle_escalated"},
                  {"status", "running"},
                  {"cycle", lifecycle_res.triggered_at_cycle},
                  {"trigger_cell", lifecycle_res.trigger_cell_id},
                  {"trigger_reason", lifecycle_res.trigger_reason}});
        }

        stage = "restart";
        const auto restart_bytes =
            request.restart_from.empty() ? std::string{} : read_restart(request, contract);
        stage = "initialization";
        Simulation sim(std::move(scenario));
        stage = "restart";
        if (!request.restart_from.empty())
            sim.restore_checkpoint(restart_bytes, contract);
        stage = "execution";
        last_confirmed_time = sim.time_s();
        const double started_at_s = sim.time_s();
        const auto first_step = sim.step_count();
        std::size_t event_cursor = request.restart_from.empty() ? 0 : sim.events().size();
        std::size_t checkpoint_number = 0;
        double last_observation = -1., last_recording = -1., last_progress = -request.progress_interval_wall_s;
        double last_checkpoint_wall = elapsed();
        std::ofstream observations, physical_events;
        observations.exceptions(std::ios::failbit | std::ios::badbit);
        physical_events.exceptions(std::ios::failbit | std::ios::badbit);
        observations.open(output_directory / "observations.ndjson");
        physical_events.open(output_directory / "events.ndjson");
        std::unique_ptr<TrajectoryWriter> recorder;
        if (request.recording_enabled)
            recorder = std::make_unique<TrajectoryWriter>(output_directory);

        auto observe = [&](bool force) {
            if (sim.time_s() == last_observation)
                return;
            if (force || sim.time_s() >= last_observation + request.observation_interval_s) {
                observations << cell_snapshot(sim).dump() << '\n';
                last_observation = sim.time_s();
            }
        };
        auto record = [&](bool force) {
            if (!recorder || sim.time_s() == last_recording)
                return;
            if (force || sim.time_s() >= last_recording + request.recording_interval_s) {
                recorder->append(sim);
                last_recording = sim.time_s();
            }
        };
        auto progress = [&](bool force) {
            if (force || elapsed() - last_progress >= request.progress_interval_wall_s) {
                observations.flush();
                emit({{"type", "progress"},
                      {"status", "running"},
                      {"time_s", sim.time_s()},
                      {"target_time_s", sim.scenario().settings.duration_s},
                      {"steps", sim.step_count()},
                      {"max_temperature_k", sim.max_temperature_k()}});
                last_progress = elapsed();
            }
        };
        if (request.mode == "full_3d") {
            emit({{"type", "started"},
                  {"status", "running"},
                  {"mode", request.mode},
                  {"build_id", build_id()},
                  {"device", sim.device_name()},
                  {"started_at_s", started_at_s}});
        }
        observe(true);
        record(true);
        progress(true);

        std::string status = "completed", reason = "duration_reached";
        int exit_code = 0;
        double prev_max_t = sim.max_temperature_k();
        double cooling_since_s = -1.;
        bool equilibrium_returned = false;

        while (!sim.finished()) {
            if (stop && stop()) {
                status = "cancelled";
                reason = "cancel_requested";
                exit_code = 130;
                break;
            }
            if ((request.wall_time_limit_s > 0. && elapsed() >= request.wall_time_limit_s) ||
                (request.step_limit > 0 && sim.step_count() - first_step >= request.step_limit)) {
                status = "limit_reached";
                reason = "resource_limit";
                exit_code = 124;
                break;
            }
            // Exactly the same stepping as run_to_end(). Observation does not
            // cap dt, change output_interval_s, or interrupt an outer interval.
            sim.advance();
            last_confirmed_time = sim.time_s();

            // Track whether temperature is relaxing (dT/dt <= 0) vs still rising.
            const double cur_max_t = sim.max_temperature_k();
            bool any_active_runaway = false;
            for (const auto& c : sim.cells()) {
                if (c.mode == CellMode::Runaway) {
                    any_active_runaway = true;
                    break;
                }
            }
            if (cur_max_t > prev_max_t + 1e-4 || any_active_runaway) {
                cooling_since_s = -1.;
            } else if (cooling_since_s < 0.) {
                cooling_since_s = sim.time_s();
            }
            prev_max_t = cur_max_t;

            while (event_cursor < sim.events().size()) {
                const auto& e = sim.events()[event_cursor++];
                json event = {{"schema_version", schema_version},
                              {"type", "physical_event"},
                              {"time_s", e.time_s},
                              {"kind", e.kind},
                              {"entity_id", e.entity_id}};
                physical_events << event.dump() << '\n' << std::flush;
                emit(event);
            }
            observe(false);
            record(false);
            progress(false);
            if (request.checkpoint_interval_wall_s > 0. &&
                elapsed() - last_checkpoint_wall >= request.checkpoint_interval_wall_s) {
                save_restart(output_directory, request, sim, contract, checkpoint_number++);
                last_checkpoint_wall = elapsed();
                emit({{"type", "checkpoint"}, {"time_s", sim.time_s()}, {"manifest", "checkpoint.json"}});
            }
            if (request.mode == "mixed_lifecycle_to_3d" && sim.time_s() >= request.lifecycle.runaway_window_s) {
                if (cooling_since_s >= 0. &&
                    (sim.time_s() - cooling_since_s) >= request.lifecycle.relaxation_hold_s) {
                    equilibrium_returned = true;
                    reason = sim.runaway_order().empty() ? "relaxed_to_equilibrium" : "runaway_relaxed";
                    break;
                }
            }
        }
        observe(true);
        record(true);
        observations.flush();
        if (recorder)
            recorder->finish();

        const double residual = sim.energy_balance_residual_j();
        const double chemical_residual = sim.chemical_balance_residual_j();
        if (!std::isfinite(residual) || !std::isfinite(chemical_residual))
            throw std::runtime_error("Nonfinite final balance");
        bool wrote_checkpoint = checkpoint_number > 0;
        if (request.save_final_checkpoint) {
            save_restart(output_directory, request, sim, contract, checkpoint_number++);
            wrote_checkpoint = true;
        }
        observations.close();
        physical_events.close();

        json order = json::array();
        for (auto i : sim.runaway_order())
            order.push_back(sim.scenario().cells[i].id);

        json artifacts = {{"scene", "scene.json"},
                          {"observations", "observations.ndjson"},
                          {"events", "events.ndjson"},
                          {"provenance", "provenance.json"}};
        if (wrote_checkpoint)
            artifacts["checkpoint"] = "checkpoint.json";
        if (request.recording_enabled) {
            artifacts["trajectory"] = "trajectory.cbor.z";
            artifacts["trajectory_index"] = "trajectory.index.json";
        }
        if (request.mode == "mixed_lifecycle_to_3d")
            artifacts["cycles"] = "cycles.ndjson";

        json result = identity;
        result.update({{"status", status},
                       {"reason", reason},
                       {"mode", request.mode},
                       {"exit_code", exit_code},
                       {"build_id", build_id()},
                       {"started_at_s", started_at_s},
                       {"time_s", sim.time_s()},
                       {"target_time_s", sim.scenario().settings.duration_s},
                       {"steps", sim.step_count()},
                       {"attempt_steps", sim.step_count() - first_step},
                       {"wall_s", elapsed()},
                       {"runaway_order", order},
                       {"max_temperature_k", sim.max_temperature_k()},
                       {"thermal_equilibrium_returned",
                        cooling_since_s >= 0. && (request.mode != "mixed_lifecycle_to_3d" || equilibrium_returned)},
                       {"validation",
                        {{"scenario_expectations", expectations(sim)},
                         {"energy_balance_residual_j", residual},
                         {"chemical_balance_residual_j", chemical_residual}}},
                       {"artifacts", artifacts}});
        if (request.mode == "mixed_lifecycle_to_3d") {
            const bool had_runaway = !sim.runaway_order().empty();
            const std::string outcome =
                had_runaway ? "thermal_runaway" : (equilibrium_returned ? "relaxed_to_equilibrium" : "unresolved_rising");
            result["runaway_triggered"] = had_runaway;
            result["safety_outcome"] = outcome;
            result["lifecycle"] = {{"cycles_completed", lifecycle_res.cycles_completed},
                                   {"triggered_at_cycle", lifecycle_res.triggered_at_cycle},
                                   {"trigger_cell", lifecycle_res.trigger_cell_id},
                                   {"trigger_reason", lifecycle_res.trigger_reason},
                                   {"peak_cycle_temperature_k", lifecycle_res.peak_cycle_temperature_k}};
        }
        // Last publication: consumers must not infer success from file presence
        // or a peak in a partial trajectory. Read terminal status explicitly.
        atomic_json(output_directory / "result.json", result);
        // Once committed, result.json is authoritative even if the supervisor
        // disconnects before receiving the terminal notification.
        try {
            emit({{"type", "terminal"},
                  {"status", status},
                  {"reason", reason},
                  {"time_s", sim.time_s()},
                  {"result", "result.json"},
                  {"exit_code", exit_code}});
        } catch (...) {
        }
        return exit_code;
    } catch (const std::exception& e) {
        const bool io_failure = dynamic_cast<const std::ios_base::failure*>(&e) ||
                                dynamic_cast<const std::filesystem::filesystem_error*>(&e);
        const bool invalid = !io_failure && (stage == "validation" || stage == "restart");
        const int code = invalid ? 2 : 1;
        json error = identity;
        error.update({{"status", invalid ? "invalid_request" : "failed"},
                      {"stage", stage},
                      {"error", e.what()},
                      {"last_confirmed_time_s", last_confirmed_time},
                      {"exit_code", code},
                      {"build_id", build_id()}});
        // A failed solver may not be at a valid commit point. Do not manufacture
        // a checkpoint here; only previously published checkpoints are usable.
        if (owns_output) {
            try {
                atomic_json(output_directory / "result.json", error);
            } catch (...) {
            }
        }
        try {
            error["type"] = "terminal";
            emit(error);
        } catch (...) {
        }
        return code;
    }
}
} // namespace battery::job
