#include "editor/forms/model_properties.hpp"
#include "imgui.h"
#include "shared/form_fields.hpp"
#include <cmath>

namespace battery::ui {
namespace {
using J = nlohmann::json;
// All forms share width-safe labels, units and the same tooltip/reference source.
void number(J& object, const char* key, const char* label, double scale = 1., double offset = 0.) {
    form::number(object, key, label, scale, offset);
}
void vector(J& object, const char* key, const char* label) {
    form::vector(object, key, label);
}
bool section(const char* name) {
    ImGui::Spacing();
    return ImGui::CollapsingHeader(name);
}
} // namespace

void draw_model_properties(J& model) {
    auto& contents = model.at("contents");
    auto& thermal = contents.at("thermal");
    if (ImGui::CollapsingHeader("Heat capacity", ImGuiTreeNodeFlags_DefaultOpen)) {
    number(thermal, "heat_capacity_j_per_k", "Initial contents heat capacity [J/K]");
    ImGui::TextWrapped("Energy needed to heat the entire contents by 1 degree. Not specific heat per kg. "
                       "The metal shell is additional and has its own heat capacity.");
    if (contents.contains("conversion")) {
        auto& c = contents.at("conversion");
        ImGui::PushID("capacity_components");
        ImGui::Spacing();
        ImGui::TextUnformatted("Reactive material");
        number(c, "mass_kg", "Reactive material mass [g]", 1000);
        number(c, "reactant_cp", "Reactive material specific heat [J/(kg K)]");
        const double reactive = c.value("mass_kg", 0.) * c.value("reactant_cp", 0.);
        ImGui::TextWrapped("Contribution: %.3f g x %.3f J/(kg K) / 1000 = %.3f J/K",
                           1000 * c.value("mass_kg", 0.), c.value("reactant_cp", 0.), reactive);
        double liquid = 0.;
        if (c.contains("volatile_phase")) {
            auto& v = c.at("volatile_phase");
            ImGui::Spacing();
            ImGui::TextUnformatted("Evaporating liquid");
            number(v, "initial_mass_kg", "Liquid mass [g]", 1000);
            number(v, "liquid_cp", "Liquid specific heat [J/(kg K)]");
            liquid = v.value("initial_mass_kg", 0.) * v.value("liquid_cp", 0.);
            ImGui::TextWrapped("Contribution: %.3f g x %.3f J/(kg K) / 1000 = %.3f J/K",
                               1000 * v.value("initial_mass_kg", 0.), v.value("liquid_cp", 0.), liquid);
        }
        const double total = thermal.at("heat_capacity_j_per_k");
        const double inert = total - reactive - liquid;
        ImGui::Spacing();
        ImGui::TextUnformatted("Heat capacity balance");
        ImGui::TextWrapped("Reactive material: %.3f J/K\nLiquid: %.3f J/K\n"
                           "Other inert contents (total minus components): %.3f J/K",
                           reactive, liquid, inert);
        if (inert <= 0.) {
            ImGui::PushStyleColor(ImGuiCol_Text, ImVec4{1, .45f, .3f, 1});
            ImGui::TextWrapped("Cannot apply: total %.3f J/K must be greater than the components' "
                               "%.3f J/K. Increase the total above, or reduce the mass / specific heat "
                               "in the fields directly above. No values are adjusted automatically.",
                               total, reactive + liquid);
            ImGui::PopStyleColor();
        } else {
            ImGui::TextWrapped("Balance valid. Component heat capacities are included in the total, "
                               "not added on top of it. The shell is separate.");
        }
        ImGui::Spacing();
        ImGui::TextUnformatted("Heat storage after reaction");
        number(c, "activated_cp", "R2 precursor specific heat [J/(kg K)]");
        number(c, "residue_cp", "Reaction residue specific heat [J/(kg K)]");
        ImGui::TextWrapped("These two values determine heat capacity as the composition changes. "
                           "Changing component properties does not automatically change the total above.");
        ImGui::PopID();
    }
    }
    if (section("Internal conduction")) {
        vector(thermal, "conductivity_w_per_m_k", "Contents thermal conductivity [W/(m K)]");
        if (contents.contains("conversion"))
            vector(contents.at("conversion"), "residue_conductivity",
                   "Residue / original conductivity ratio (dimensionless)");
        ImGui::TextWrapped("Local model axes. These values describe conduction, not heat storage. "
                           "State-dependent connectivity further modifies the heat flow.");
        if (thermal.contains("bulk_connectivity")) {
            auto& b = thermal.at("bulk_connectivity");
            number(b, "background_factor", "Background conduction multiplier");
            number(b, "active_factor", "State-dependent conduction multiplier");
            number(b, "destroyed_background_factor", "Background multiplier after destruction");
            number(b, "destroyed_active_factor", "State-dependent multiplier after destruction");
        }
    }
    if (contents.contains("conversion")) {
        auto& c = contents.at("conversion");
        ImGui::PushID("conversion");
        if (section("R1: degradation")) {
            ImGui::TextWrapped(
                "Thermal and optional charge-induced degradation share the finite R1 inventory. R1 is heat-neutral.");
            number(c, "degradation_rate_per_s", "Degradation rate at reference temperature [1/s]");
            number(c, "degradation_reference_k", "R1 reference temperature [C]", 1, -273.15);
            number(c, "degradation_activation_j_per_mol", "R1 Arrhenius activation energy [kJ/mol]", .001);
            double access_time = c.value("degradation_access_time_s", 0.);
            if (form::input("R1 minimum access timescale [s; 0 = no ceiling]", &access_time,
                            "%.8g", "degradation_access_time_s") && std::isfinite(access_time))
                c["degradation_access_time_s"] = access_time;
            ImGui::TextWrapped("At high temperature R1 approaches 1 / timescale per second. "
                               "This slows access to the remaining stock; it adds no energy or mass.");
            double charge_aging = c.value("charge_degradation_per_nominal_charge", 0.);
            if (form::input("R1 aging per nominal charge [0 = disabled]", &charge_aging,
                            "%.8g", "charge_degradation_per_nominal_charge") && std::isfinite(charge_aging))
                c["charge_degradation_per_nominal_charge"] = charge_aging;
            number(c, "precursor_yield", "Fraction of degraded mass becoming R2 precursor [0..1]");
            number(c, "initial_precursor_fraction", "Initial degraded R2 precursor mass fraction [0..1]");
            number(c, "initial_charged_fraction", "Initial protected charged mass fraction [0..1]");
        }
        if (section("R2: runaway")) {
            ImGui::TextWrapped("R2 consumes precursor released by R1. Optional internal short releases stored charge independently; see the next section.");
            number(c, "reaction_rate_per_s", "R2 reaction rate at reference temperature [1/s]");
            number(c, "reaction_reference_k", "R2 reference temperature [C]", 1, -273.15);
            number(c, "reaction_activation_j_per_mol", "R2 Arrhenius activation energy [kJ/mol]", .001);
            number(c, "net_heat_j_per_kg", "Chemical energy per reacted mass [kJ/kg]", .001);
            number(c, "gas_yield", "Reacted mass converted to gas [kg/kg]");
            number(c, "gas_yield_max", "Maximum gas mass yield [kg/kg]");
            number(c, "gas_chemical_fraction", "Released chemical energy retained as gas fuel [0..1]");
            ImGui::TextWrapped("R3 combustion parameters are in Gas model / R3. "
                               "They apply to all gas volumes, including newly generated ones.");
        }
        if (section("Internal short (R1)")) {
            if (c.contains("full_charge_energy_j")) {
                number(c,"full_charge_energy_j","Electrical energy at full charge [kJ/cell]",.001);
                ImGui::TextWrapped("Independent of R2 chemical heat. Initial charge fraction scales this reserve. "
                                   "Charging and short discharge do not change material heat capacity.");
            } else {
                const double legacy_energy=c.at("mass_kg").get<double>()*c.at("net_heat_j_per_kg").get<double>();
                ImGui::TextWrapped("LEGACY: electrical capacity follows R2 heat (currently %.3f kJ/cell); "
                                   "charge also affects heat capacity. Separate before fitting chemistry.",legacy_energy*.001);
                if (ImGui::Button("Separate charge energy")) {
                    c["full_charge_energy_j"]=legacy_energy;
                    form::changed("full_charge_energy_j");
                }
                ImGui::TextWrapped("Migration keeps the energy reserve but removes SOC-dependent capacity. "
                                   "Review the contents heat capacity above before running.");
            }
            bool enabled=c.contains("internal_short") && c.at("internal_short").value("enabled",false);
            if (ImGui::Checkbox("Enable internal short",&enabled)) {
                if (!c.contains("internal_short"))
                    c["internal_short"]={{"enabled",false},{"onset_degradation",.3},
                                         {"full_degradation",.5},{"discharge_time_s",3.}};
                c["internal_short"]["enabled"]=enabled;
                if(!enabled)c["internal_short"]["shared_cell_reservoir"]=false;
                form::changed("internal_short");
            }
            if (c.contains("internal_short")) {
                auto& q=c.at("internal_short");
                bool shared=q.value("shared_cell_reservoir",false);
                if (ImGui::Checkbox("Connected charge reservoir within battery",&shared)) {
                    q["shared_cell_reservoir"]=shared;
                    form::changed("internal_short");
                }
                ImGui::TextWrapped("Connected mode: all stored charge can feed local damaged paths. "
                    "Heat stays at those paths. Requires separate electrical energy above; diagnostic law.");
                number(q,"onset_degradation","R1 damage: short begins [%]",100.);
                number(q,"full_degradation","R1 damage: full short conductance [%]",100.);
                number(q,"discharge_time_s","Charge decay time at full conductance [s]");
            }
            ImGui::TextWrapped("Conductance rises continuously between the two R1 damage levels. "
                "Stored charge becomes local heat, not gas fuel. R2 chemistry remains separate. "
                "New controls start at diagnostic, uncalibrated values; no temperature floor is imposed.");
        }
        if (c.contains("volatile_phase") && section("Liquid and evaporation")) {
            auto& v = c.at("volatile_phase");
            ImGui::TextWrapped("Liquid mass and specific heat are in Heat capacity at the top of this form.");
            number(v, "density_kg_m3", "Liquid density [kg/m3]");
            number(v, "latent_j_per_kg", "Latent heat of evaporation [kJ/kg]", .001);
            number(v, "boiling_temperature_k", "Reference boiling temperature [C]", 1, -273.15);
            number(v, "saturation_reference_pa", "Reference saturation pressure [kPa]", .001);
            number(v, "relaxation_per_s", "Evaporation / condensation relaxation rate [1/s]");
            ImGui::TextWrapped("The current gas model requires common liquid species properties across "
                               "the network. Validate after editing; mass may differ between batteries.");
        }
        ImGui::PopID();
    }
    if (contents.contains("electrical") && section("Electrical properties")) {
        auto& e = contents.at("electrical");
        number(e, "resistance_ohm", "Reference internal resistance [milliohm]", 1000);
        number(e, "polarization_resistance_fraction", "RC polarization share R1/(R0+R1) [0..1)");
        number(e, "polarization_tau_s", "RC relaxation time constant [s]");
        if (!e.contains("entropic_soc_response"))
            number(e, "entropic_v_per_k", "Reversible Peltier dU_oc/dT [mV/K]", 1000);
        else
            ImGui::TextWrapped("Tabulated SOC-dependent Peltier entropic response is attached and preserved.");
        if (e.contains("soc_log_response"))
            ImGui::TextWrapped("Tabulated SOC-dependent log-impedance R(SOC) response is attached and preserved.");
        number(e, "initial_soc_fraction", "Initial SOC for Peltier / R(SOC) [0..1]");
        number(e, "nominal_capacity_coulomb", "Nominal electrical capacity [Ah]", 1. / 3600.);
        number(e, "charge_acceptance_fraction", "Charge acceptance fraction [0..1]");
        ImGui::TextWrapped("Electrical capacity (Ah) is not heat capacity (J/K). Wiring and supplied "
                           "current are configured in Circuit.");
    }
    if (model.contains("shell") && section("Shell material")) {
        auto& s = model.at("shell");
        number(s, "thickness_m", "Shell thickness [mm]", 1000);
        number(s, "density_kg_m3", "Shell material density [kg/m3]");
        number(s, "specific_heat_j_kg_k", "Shell material specific heat [J/(kg K)]");
        vector(s, "conductivity_w_per_m_k", "Shell conductivity [W/(m K)]");
        if (s.contains("contents_connectivity_per_m2")) {
            auto& contact = s.at("contents_connectivity_per_m2");
            ImGui::TextWrapped("Contents-to-shell heat exchange uses a state-dependent contact law:");
            number(contact, "background_conductance_w_per_k",
                   "Background contact conductance per area [W/(m2 K)]");
            number(contact, "active_conductance_w_per_k",
                   "State-dependent contact conductance amplitude [W/(m2 K)]");
            number(contact, "destroyed_background_conductance_w_per_k",
                   "Background contact conductance after destruction [W/(m2 K)]");
            number(contact, "destroyed_active_conductance_w_per_k",
                   "State-dependent amplitude after destruction [W/(m2 K)]");
        } else {
            number(s, "contents_contact_h", "Contents-to-shell contact conductance per area [W/(m2 K)]");
        }
        number(s, "seam_contact_h", "Between-shell-plates contact conductance per area [W/(m2 K)]");
        number(s, "damage_onset_k", "Thermal damage onset temperature [C]", 1, -273.15);
        number(s, "damage_rate_per_s", "Thermal damage rate at onset [1/s]");
        number(s, "damage_scale_k", "Temperature rise for an e-fold increase in damage rate [K]");
        ImGui::TextWrapped("Shell capacity = density x specific heat x plate volume. Face overrides "
                           "take precedence over these defaults. Edit individual faces, seams and valves "
                           "in Shell / vents. Stateful contact laws may override the simple contact value.");
    }
    ImGui::Spacing();
    ImGui::TextWrapped(
        "Shared shape and dimensions are below; selected-instance shape is also in Assembly. "
        "Face materials and rupture: Shell / vents. "
        "Additional imported laws remain intact. Parameter reference explains the exposed controls.");
}
} // namespace battery::ui
