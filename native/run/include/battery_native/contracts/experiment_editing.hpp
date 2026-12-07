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
// Clone a laboratory starter into an untitled editable experiment (clean provenance).
nlohmann::json prepare_new_laboratory(const nlohmann::json& starter_experiment);
// Duplicate a battery (default: first / named source), place it, then apply a catalog preset.
// position_m empty → keep duplicate's default +40 mm X offset.
nlohmann::json add_battery_from_preset(const nlohmann::json& experiment, const nlohmann::json& preset,
                                       const std::string& source_battery_id = {},
                                       const std::vector<double>& position_m = {});
// Flatten research layers onto a battery-sim.battery preset (still one document for apply).
nlohmann::json overlay_conversion_chemistry(const nlohmann::json& battery_preset,
                                            const nlohmann::json& chemistry_layer);
nlohmann::json overlay_fixture_mechanical(const nlohmann::json& battery_preset,
                                          const nlohmann::json& fixture_layer);
// Apply optional chemistry/fixture overlays then apply_battery_model_preset.
// base_preset empty → start from the targeted model slot / battery's current model.
nlohmann::json apply_law_layers(const nlohmann::json& experiment, const nlohmann::json& base_preset,
                                const nlohmann::json& chemistry_layer, const nlohmann::json& fixture_layer,
                                std::size_t model_index, const std::string& battery_id = {});
// Fresh / C2 / C1 from a fixture's aging_states onto one battery instance.
// Sets aging_fraction from f_deg and stores valve/fixture state under metadata.
// fixture_layer may be empty: Fresh always works; C1/C2 fall back to model metadata.
nlohmann::json apply_aging_transfer_state(const nlohmann::json& experiment, const std::string& battery_id,
                                          const std::string& state_name);
nlohmann::json apply_aging_transfer_state(const nlohmann::json& experiment, const std::string& battery_id,
                                          const std::string& state_name, const nlohmann::json& fixture_layer);
} // namespace battery
