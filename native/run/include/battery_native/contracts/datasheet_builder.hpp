#pragma once
#include <nlohmann/json_fwd.hpp>
#include <cstddef>
#include <string>

namespace battery {

// Build a validated `battery-sim.battery` v1 model together with derived engineering
// metrics from a calibrated base preset (providing intensive R1/R2, R(T,SOC), Peltier,
// and transport laws) and a client cell datasheet JSON.
//
// Returns `{ "model": <battery-sim.battery v1>, "derived": { ... } }`.
nlohmann::json build_battery_from_datasheet_with_summary(const nlohmann::json& base_preset,
                                                         const nlohmann::json& datasheet);

// Convenience wrapper returning only the validated `battery-sim.battery` v1 model JSON.
nlohmann::json build_battery_from_datasheet(const nlohmann::json& base_preset,
                                            const nlohmann::json& datasheet);

// Build a datasheet-derived battery model and apply it to an experiment (to model_index
// slot when battery_id is empty, or isolated to one battery_id when non-empty).
nlohmann::json apply_battery_datasheet(const nlohmann::json& experiment,
                                       const nlohmann::json& base_preset,
                                       const nlohmann::json& datasheet,
                                       std::size_t model_index,
                                       const std::string& battery_id = {});

} // namespace battery
