#include "battery_native/simulation/simulation.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace battery {
// Host orchestration only. Thermal evolution and macro reductions are CUDA kernels.
Simulation::Simulation(Scenario scenario)
    : scenario_(std::move(scenario)), mesh_(build_thermal_mesh(scenario_)),
      gpu_(std::make_unique<CudaSolver>(scenario_, mesh_)) {
    runtime_.max_dt_s = scenario_.settings.max_dt_s;
    runtime_.modules = scenario_.settings.modules;
    reset();
}
Simulation::~Simulation() = default;
void Simulation::reset() {
    gpu_->reset();
    time_s_ = 0;
    step_count_ = 0;
    last_dt_s_ = 0;
    next_failure_ = 0;
    outer_step_count_ = 0;
    last_substep_count_ = 0;
    last_interval_s_ = 0;
    next_history_s_ = scenario_.settings.output_interval_s;
    events_.clear();
    runaway_order_.clear();
    history_ = {};
    gas_channels_.assign(scenario_.gas_channels.size(), {});
    history_.temperature_k.resize(scenario_.cells.size());
    history_.cell_damage.resize(scenario_.cells.size());
    history_.conductance_w_per_k.resize(scenario_.interfaces.size());
    history_.edge_l_ratio.resize(scenario_.interfaces.size());
    primary_cells_.assign(scenario_.cells.size(), false);
    for (const auto& event : scenario_.primary_failures)
        primary_cells_[event.cell_index] = true;
    gpu_->download_macros(cells_, interfaces_);
    heating_states_.clear();
    for (const auto& protocol : scenario_.heating_protocols) {
        validate_heating_protocol(protocol);
        if (protocol.heater_object < 0 || protocol.sensor_object < 0 ||
            protocol.heater_object >= int(cells_.size()) || protocol.sensor_object >= int(cells_.size()))
            throw std::invalid_argument("Unknown heating protocol object");
        HeatingProtocolState state;
        state.previous_temperature_k = cells_[protocol.sensor_object].temperature_k;
        heating_states_.push_back(state);
        gpu_->set_resistive_heater_power(protocol.heater_object, 0.);
    }
    initial_energy_j_ = stored_energy_j();
    boundary_energy_out_j_ = 0;
    auto before = cells_;
    for (auto& c : before)
        c.runaway_started_s = -1;
    apply_scheduled();
    gpu_->download_macros(cells_, interfaces_);
    collect_events(before, interfaces_);
    field_dirty_ = true;
    std::vector<GasState> initial_gas;
    gpu_->download_gas_states(initial_gas, gas_channels_);
    observe_temperatures(initial_gas, true);
    record_history();
}
void Simulation::apply_scheduled() {
    while (next_failure_ < scenario_.primary_failures.size() &&
           scenario_.primary_failures[next_failure_].time_s <= time_s_ + 1e-10) {
        const auto& e = scenario_.primary_failures[next_failure_++];
        gpu_->ignite(e.cell_index, e.thermal_volume, e.time_s);
    }
}
void Simulation::collect_events(const std::vector<CellState>& old,
                                const std::vector<InterfaceState>& old_edges) {
    for (std::size_t i = 0; i < cells_.size(); ++i) {
        const auto& s = cells_[i];
        if (scenario_.cells[i].is_battery && s.runaway_started_s >= 0 && old[i].runaway_started_s < 0) {
            runaway_order_.push_back(i);
            bool prescribed = false;
            for (const auto& e : scenario_.primary_failures)
                prescribed =
                    prescribed || (e.cell_index == i && std::abs(e.time_s - s.runaway_started_s) < 1e-9);
            events_.push_back({s.runaway_started_s, prescribed ? "runaway_primary" : "runaway_secondary",
                               scenario_.cells[i].id});
        }
        if (s.mode == CellMode::Spent && old[i].mode != CellMode::Spent)
            events_.push_back({time_s_,
                               scenario_.cells[i].is_battery ? "runaway_complete" : "material_destroyed",
                               scenario_.cells[i].id});
        else if (s.spent_fraction > old[i].spent_fraction + 1e-12)
            events_.push_back({time_s_, "thermal_volume_destroyed", scenario_.cells[i].id});
        if (s.mode == CellMode::Quenched && old[i].mode != CellMode::Quenched)
            events_.push_back({time_s_, "reaction_quenched", scenario_.cells[i].id});
        if (s.mode == CellMode::Runaway && old[i].mode == CellMode::Quenched)
            events_.push_back({time_s_, "reaction_resumed", scenario_.cells[i].id});
    }
    for (std::size_t i = 0; i < interfaces_.size(); ++i) {
        const auto& s = interfaces_[i];
        if (s.destroyed_fraction > old_edges[i].destroyed_fraction + 1e-12)
            events_.push_back({time_s_, "interface_destroyed", scenario_.interfaces[i].id});
        else if (s.phase != old_edges[i].phase)
            events_.push_back({time_s_,
                               std::string("phase_") + name(old_edges[i].phase) + "_to_" + name(s.phase),
                               scenario_.interfaces[i].id});
    }
}
bool Simulation::finished() const {
    return time_s_ >= scenario_.settings.duration_s - 1e-10;
}
bool Simulation::step(double dt_cap_s) {
    if (finished())
        return false;
    if (std::isnan(dt_cap_s) || dt_cap_s <= 0)
        throw std::runtime_error("Invalid substep cap");
    for (double x :
         {runtime_.max_dt_s, runtime_.interface_conductance_scale, runtime_.ambient_conductance_scale,
          runtime_.damage_rate_scale, runtime_.runaway_power_scale})
        if (!std::isfinite(x) || x < 0)
            throw std::runtime_error("Invalid CUDA runtime parameter");
    if (runtime_.max_dt_s == 0)
        throw std::runtime_error("max_dt_s must be positive");
    if (scenario_.settings.minimum_dt_s > 0. && runtime_.max_dt_s < scenario_.settings.minimum_dt_s)
        throw std::runtime_error("Runtime max_dt_s cannot be below minimum_dt_s");
    double cap = std::min(
        {dt_cap_s, runtime_.max_dt_s, scenario_.settings.duration_s - time_s_, next_history_s_ - time_s_});
    if (next_failure_ < scenario_.primary_failures.size())
        cap = std::min(cap, scenario_.primary_failures[next_failure_].time_s - time_s_);
    if (cap <= 0)
        throw std::runtime_error("CUDA host clock collapsed");
    auto old = cells_;
    auto old_edges = interfaces_;
    auto proposed_heating = heating_states_;
    for (std::size_t i = 0; i < proposed_heating.size(); ++i) {
        const auto& protocol = scenario_.heating_protocols[i];
        proposed_heating[i] = heating_command(protocol, heating_states_[i], time_s_,
                                              cells_[protocol.sensor_object].temperature_k);
        gpu_->set_resistive_heater_power(protocol.heater_object, proposed_heating[i].commanded_power_w);
    }
    last_dt_s_ = gpu_->step(time_s_, cap, scenario_.settings.stability_factor, runtime_);
    if (!std::isfinite(last_dt_s_) || last_dt_s_ <= 0 || time_s_ + last_dt_s_ == time_s_)
        throw std::runtime_error("CUDA timestep collapsed");
    time_s_ += last_dt_s_;
    ++step_count_;
    for (std::size_t i = 0; i < proposed_heating.size(); ++i)
        if (proposed_heating[i].stopped && !heating_states_[i].stopped)
            events_.push_back(
                {proposed_heating[i].cutoff_time_s, "heater_cutoff", scenario_.heating_protocols[i].id});
    heating_states_ = std::move(proposed_heating);
    apply_scheduled();
    std::vector<double> observed_gas;
    std::vector<ChannelObservation> channels;
    // Inventories were validated on-device before commit. Observers need only
    // temperatures and opening transitions, not the entire transport state.
    gpu_->download_step_observations(cells_, interfaces_, observed_gas, channels);
    field_dirty_ = true;
    for (std::size_t i = 0; i < channels.size(); ++i) {
        if (channels[i].open && !gas_channels_[i].open)
                events_.push_back({channels[i].opened_s,
                                   scenario_.gas_channels[i].rupture ? "shell_rupture" : "vent_open",
                                   scenario_.gas_channels[i].id});
        gas_channels_[i].open = channels[i].open;
        gas_channels_[i].opened_s = channels[i].opened_s;
    }
    boundary_energy_out_j_ = 0;
    for (const auto& c : cells_) {
        if (!std::isfinite(c.temperature_k) || c.min_temperature_k <= 0)
            throw std::runtime_error("Nonphysical CUDA temperature");
        boundary_energy_out_j_ += c.boundary_energy_out_j;
    }
    collect_events(old, old_edges);
    observe_temperature_values(observed_gas);
    if (next_history_s_ <= time_s_ + 1e-10) {
        record_history();
        next_history_s_ += scenario_.settings.output_interval_s;
    }
    return true;
}
bool Simulation::advance_batch(unsigned maximum_steps, double horizon_s) {
    if (finished()) return false;
    if (!maximum_steps || std::isnan(horizon_s) || horizon_s <= 0.)
        throw std::invalid_argument("Invalid simulation batch");
    if (!gpu_->supports_device_batch()) return step(horizon_s);
    double end = std::min({scenario_.settings.duration_s, next_history_s_, time_s_+horizon_s});
    if (next_failure_ < scenario_.primary_failures.size())
        end = std::min(end, scenario_.primary_failures[next_failure_].time_s);
    auto observed = gpu_->advance_device_batch(time_s_, end, maximum_steps,
        scenario_.settings.stability_factor, runtime_, heating_states_);
    for (auto& sample : observed.steps) {
        auto old = std::move(cells_);
        auto old_edges = std::move(interfaces_);
        time_s_ = sample.time_s; last_dt_s_ = sample.dt_s; ++step_count_;
        for (std::size_t i = 0; i < sample.heating.size(); ++i)
            if (sample.heating[i].stopped && !heating_states_[i].stopped)
                events_.push_back({sample.heating[i].cutoff_time_s, "heater_cutoff", scenario_.heating_protocols[i].id});
        heating_states_ = std::move(sample.heating);
        // The GPU batch ends at prescribed discontinuities. Apply the external
        // event before publishing that final sample, exactly as step() does.
        if (next_failure_ < scenario_.primary_failures.size() &&
            scenario_.primary_failures[next_failure_].time_s <= time_s_+1e-10) {
            apply_scheduled();
            gpu_->download_step_observations(sample.cells, sample.interfaces, sample.gas_temperature_k, sample.channels);
        }
        cells_ = std::move(sample.cells); interfaces_ = std::move(sample.interfaces);
        field_dirty_ = true;
        for (std::size_t i = 0; i < sample.channels.size(); ++i) {
            const auto& ch = sample.channels[i];
            if (ch.open && !gas_channels_[i].open)
                events_.push_back({ch.opened_s, scenario_.gas_channels[i].rupture ? "shell_rupture" : "vent_open",
                                   scenario_.gas_channels[i].id});
            gas_channels_[i].open = ch.open; gas_channels_[i].opened_s = ch.opened_s;
        }
        boundary_energy_out_j_ = 0.;
        for (const auto& c : cells_) boundary_energy_out_j_ += c.boundary_energy_out_j;
        collect_events(old, old_edges);
        observe_temperature_values(sample.gas_temperature_k);
        if (next_history_s_ <= time_s_+1e-10) {
            record_history(); next_history_s_ += scenario_.settings.output_interval_s;
        }
    }
    if (!observed.error.empty()) throw std::runtime_error(observed.error);
    if (observed.steps.empty()) throw std::runtime_error("Device batch made no progress");
    return true;
}
bool Simulation::advance(const std::function<bool()>& stop_after_substep) {
    last_substep_count_ = 0;
    last_interval_s_ = 0;
    if (finished())
        return false;
    const double interval =
        scenario_.settings.step_interval_s > 0 ? scenario_.settings.step_interval_s : runtime_.max_dt_s;
    if (!std::isfinite(interval) || interval <= 0)
        throw std::runtime_error("Invalid outer step interval");
    const double begin = time_s_, end = std::min(begin + interval, scenario_.settings.duration_s);
    if (end <= begin)
        throw std::runtime_error("Outer step clock collapsed");
    const auto before = step_count_;
    while (!finished() && time_s_ < end - 1e-12) {
        if (!(stop_after_substep ? step(end-time_s_) : advance_batch(64, end-time_s_)))
            break;
        if (stop_after_substep && stop_after_substep())
            break;
    }
    last_substep_count_ = step_count_ - before;
    last_interval_s_ = time_s_ - begin;
    if (last_substep_count_ == 0)
        throw std::runtime_error("Outer step made no progress");
    ++outer_step_count_;
    return true;
}
void Simulation::run_to_end() {
    while (advance()) {
    }
}
} // namespace battery
