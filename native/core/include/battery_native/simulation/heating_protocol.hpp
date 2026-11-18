#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace battery {
// Experimental apparatus, NOT a material/chemistry law or a temperature clamp.
struct HeatingProtocol {
    std::string id, heater_id, sensor_id;
    int heater_object = -1, sensor_object = -1;
    double initial_temperature_k = 298.15, ramp_k_per_s = .1;
    double feedforward_w = 4.5, proportional_w_per_k = 1., maximum_power_w = 30.;
    double cutoff_temperature_k = 773.15, cutoff_rate_k_per_s = 10.;
};
struct HeatingProtocolState {
    double previous_time_s = 0., previous_temperature_k = 298.15;
    double commanded_power_w = 0., cutoff_time_s = -1.;
    bool stopped = false;
};
// Trivially copyable controller law, shared by CPU reference and GPU graph.
struct HeatingControlLaw {
    int heater_object, sensor_object;
    double initial_temperature_k, ramp_k_per_s, feedforward_w, proportional_w_per_k;
    double maximum_power_w, cutoff_temperature_k, cutoff_rate_k_per_s;
};
inline HeatingControlLaw heating_control_law(const HeatingProtocol& p) {
    return {p.heater_object, p.sensor_object, p.initial_temperature_k, p.ramp_k_per_s,
            p.feedforward_w, p.proportional_w_per_k, p.maximum_power_w,
            p.cutoff_temperature_k, p.cutoff_rate_k_per_s};
}
#ifdef __CUDACC__
__host__ __device__
#endif
inline HeatingProtocolState heating_control(const HeatingControlLaw& p, HeatingProtocolState state,
                                            double time, double sensor_temperature) {
    const double dt = time - state.previous_time_s;
    const double rate = dt > 0. ? (sensor_temperature - state.previous_temperature_k) / dt : 0.;
    if (!state.stopped && sensor_temperature >= p.cutoff_temperature_k &&
        (p.cutoff_rate_k_per_s == 0. || rate >= p.cutoff_rate_k_per_s)) {
        state.stopped = true;
        state.cutoff_time_s = time;
    }
    const double target = p.initial_temperature_k + p.ramp_k_per_s * time;
    const double power = p.feedforward_w + p.proportional_w_per_k * (target - sensor_temperature);
    state.commanded_power_w = state.stopped ? 0. : (power < 0. ? 0. : power > p.maximum_power_w ? p.maximum_power_w : power);
    state.previous_time_s = time;
    state.previous_temperature_k = sensor_temperature;
    return state;
}
inline void validate_heating_protocol(const HeatingProtocol& p) {
    for (double x : {p.initial_temperature_k, p.maximum_power_w, p.cutoff_temperature_k})
        if (!std::isfinite(x) || x <= 0.)
            throw std::invalid_argument("Invalid heating protocol");
    // Zero gain/ramp represents a constant-power apparatus with a cutoff.
    // Zero cutoff rate disables the rate condition (including during cooling).
    for (double x : {p.ramp_k_per_s, p.proportional_w_per_k, p.cutoff_rate_k_per_s})
        if (!std::isfinite(x) || x < 0.)
            throw std::invalid_argument("Invalid heating protocol");
    if (!std::isfinite(p.feedforward_w) || p.feedforward_w < 0. || p.feedforward_w > p.maximum_power_w)
        throw std::invalid_argument("Invalid heating feedforward");
}
// Pure proposed state: retrying a thermal prepare cannot consume controller time
// or latch a cutoff. Commit this state only with the same accepted physical step.
inline HeatingProtocolState heating_command(const HeatingProtocol& p, HeatingProtocolState state, double time,
                                            double sensor_temperature) {
    if (!std::isfinite(time) || time < state.previous_time_s || !std::isfinite(sensor_temperature) ||
        sensor_temperature <= 0.)
        throw std::invalid_argument("Nonphysical heating observation");
    return heating_control(heating_control_law(p), state, time, sensor_temperature);
}
} // namespace battery
