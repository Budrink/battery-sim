#pragma once
#include <nlohmann/json_fwd.hpp>
#include <string>
#include <vector>
#include <cstdint>
namespace battery {
// Imported patch routes stay local: change only the rupture randomness on one face.
nlohmann::json set_explicit_face_randomness(const nlohmann::json&, const std::string& battery_id,
    const std::string& face, bool stochastic, double weakening, double fragment_fraction, std::uint64_t seed);
// Explicit apparatus creation, never a fitted material change. Returns a validated copy.
nlohmann::json add_external_heater(const nlohmann::json&, const std::string& battery_id,
                                   const std::string& face, double power_w, double contact_h,
                                   double capacity_j_k, bool temperature_control, double ramp_k_s,
                                   double cutoff_temperature_k = 773.15, double cutoff_rate_k_s = 10.,
                                   bool constant_power_cutoff = false);
// One thermal reservoir and controller; wrap distributes its contact over the
// four lateral shell faces. A cylinder's +/-z mount is a circular end disk.
nlohmann::json set_heater_mount(const nlohmann::json&, const std::string& heater_id,
                                const std::string& battery_id, const std::string& face);
// Update an existing controller, or attach a latched cutoff to a constant heater.
nlohmann::json set_heater_cutoff(const nlohmann::json&, const std::string& heater_id,
                                 double cutoff_temperature_k, double cutoff_rate_k_s);
nlohmann::json duplicate_battery(const nlohmann::json&, const std::string& battery_id);
// Object operations return a validated copy; shared material models are retained.
nlohmann::json duplicate_element(const nlohmann::json&, const std::string& object_id);
nlohmann::json delete_element(const nlohmann::json&, const std::string& object_id);
// Object-local conductivity preset, not a measured material replacement.
// Keeps heat capacity, damage law, dimensions and contact resistances unchanged.
nlohmann::json set_pad_conductivity_preset(const nlohmann::json&, const std::string& object_id,
                                           const std::string& kind);
nlohmann::json set_enclosure(const nlohmann::json&, const std::string& id, const std::string& gas_compartment,
                             const nlohmann::json& properties);
nlohmann::json set_shell_face(const nlohmann::json&, const std::string& battery_id, const std::string& face,
                              const nlohmann::json& material, const nlohmann::json& opening_channel,
                              const std::string& destination);
// Dimensions: prism [x,y,z], cylinder [radius,height], all metres.
// Isolates the selected instance's model. Does not infer new gas/contact routes.
nlohmann::json set_battery_geometry(const nlohmann::json&, const std::string& battery_id,
                                    const std::string& kind, const std::vector<double>& dimensions_m);
// Apply a validated `battery-sim.battery` v1 preset to either one battery instance
// (isolating or reusing the model entry) or an entire shared model slot (`battery_id` empty).
// Updates equal-volume cylinder surrogates, local ports, conforming pore gas volumes and vent routes,
// then runs full contract + scenario validation.
nlohmann::json apply_battery_model_preset(const nlohmann::json& experiment, const nlohmann::json& preset,
                                          std::size_t model_index, const std::string& battery_id = {});
} // namespace battery
