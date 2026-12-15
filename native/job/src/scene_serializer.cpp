// Layer 5 (Worker Job Adapter): Scene/observation/trajectory serialization
// and atomic checkpoint read/write helpers.

#include "runner_internal.hpp"
#include "artifacts.hpp"
#include "battery_native/io/checkpoint_io.hpp"

#include <stdexcept>

namespace battery::job::detail {
using nlohmann::json;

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
    json fracture_pixels = json::array();
    for (const auto& px : diag.fracture_pixels) {
        if (px.opening_fraction > 0.) {
            fracture_pixels.push_back(json::array({px.object, px.local, px.opening_fraction}));
        }
    }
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

TrajectoryWriter::TrajectoryWriter(const std::filesystem::path& output_dir)
    : index_path_(output_dir / "trajectory.index.json") {
    stream_.exceptions(std::ios::failbit | std::ios::badbit);
    stream_.open(output_dir / "trajectory.cbor.z", std::ios::binary | std::ios::trunc);
    offsets_.push_back(0);
}

void TrajectoryWriter::append(const Simulation& sim) {
    const auto cbor = json::to_cbor(recording_frame(sim));
    const auto compressed = zlib_compress(cbor);
    stream_.write(reinterpret_cast<const char*>(compressed.data()),
                  static_cast<std::streamsize>(compressed.size()));
    times_.push_back(sim.time_s());
    offsets_.push_back(offsets_.back() + compressed.size());
}

void TrajectoryWriter::finish() {
    stream_.close();
    atomic_json(index_path_, {{"format", "tungar-trajectory-v1"},
                              {"schema_version", schema_version},
                              {"codec", "cbor-zlib"},
                              {"time_s", times_},
                              {"offsets", offsets_}});
}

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

} // namespace battery::job::detail
