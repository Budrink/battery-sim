#pragma once
// Optional observation-only trace. No physics, parameters or integration changes.
#include "battery_native/gas/mixing/gas_thermal_contact.hpp"
#include <map>
#include <string>

namespace battery::calibration {
// Read-only path audit. A maximum pressure over several pores cannot be
// compared to the sum of their openings: retain matched endpoints and areas.
template<class Scenario, class Diagnostics>
void record_gas_paths(nlohmann::json& row, const Scenario& scenario,
                      const Diagnostics& diagnostics,
                      const std::vector<double>& averaged_pressure) {
    std::vector<bool> selected(scenario.gas_compartments.size());
    for (std::size_t i=0; i<selected.size(); ++i) {
        const auto& id=scenario.gas_compartments[i].id;
        selected[i]=id.starts_with("inside-B10-");
        if (!selected[i]) continue;
        const auto& g=diagnostics.gas[i];
        row["gas_path_audit"]["pores"][id]={{"pressure_pa",g.pressure_pa},
            {"filtered_pressure_pa",averaged_pressure.at(i)},
            {"temperature_k",g.temperature_k},{"mass_kg",g.mass_kg},
            {"vapor_kg",g.vapor_kg},{"free_volume_m3",g.free_volume_m3}};
    }
    row["gas_path_audit"]["pressure_filter_s"]=scenario.gas_model.shell_pressure_average_s;
    for (std::size_t i=0; i<scenario.gas_channels.size(); ++i) {
        const auto& c=scenario.gas_channels[i];
        if (!selected[c.from] && !(c.to>=0 && selected[c.to])) continue;
        const auto& q=diagnostics.channels[i];
        row["gas_path_audit"]["channels"][c.id]={{"from",scenario.gas_compartments[c.from].id},
            {"to",c.to>=0?scenario.gas_compartments[c.to].id:"ambient"},
            {"area_m2",q.effective_area_m2},{"discharge_coefficient",c.discharge_coefficient},
            {"from_pressure_pa",diagnostics.gas[c.from].pressure_pa},
            {"to_pressure_pa",c.to>=0?diagnostics.gas[c.to].pressure_pa:c.outside_pressure_pa},
            {"from_filtered_pressure_pa",averaged_pressure.at(c.from)},
            {"to_filtered_pressure_pa",c.to>=0?averaged_pressure.at(c.to):c.outside_pressure_pa},
            {"net_mass_kg",q.transferred_kg},{"net_energy_j",q.transferred_energy_j},
            {"flow_kg_s_snapshot",q.mass_flow_kg_s}};
    }
}
inline bool selected_heat_path(const std::string& id) {
    return id == "B10" || id == "B17" || id == "B18" ||
           id.starts_with("B10:case:") || id.starts_with("B17:case:") || id.starts_with("B18:case:");
}
// Observations only: keep enclosure heating and actual open-boundary ledgers
// visible when testing a fixture hypothesis. No prescribed cooling term.
template<class Scenario, class Diagnostics>
void record_boundary_paths(nlohmann::json& row, const Scenario& scenario,
                           Simulation& sim, const Diagnostics& diagnostics) {
    for (std::size_t i=0; i<scenario.cells.size(); ++i) {
        const auto& id=scenario.cells[i].id;
        if (!id.starts_with("ABS")) continue;
        const auto& state=sim.cells()[i];
        row["heat_paths"]["enclosure"][id]={{"mean_c",state.temperature_k-273.15},
            {"max_c",state.max_temperature_k-273.15},{"stored_energy_j",state.stored_energy_j}};
        double area=0.,work=0.,mass=0.,energy=0.,chemical=0.;
        for (std::size_t j=0;j<scenario.gas_channels.size();++j) {
            if (scenario.gas_channels[j].shell_object!=int(i)) continue;
            const auto& c=diagnostics.channels[j];
            area+=c.effective_area_m2;work+=c.fracture_work_j;
            mass+=c.transferred_kg;energy+=c.transferred_energy_j;
            chemical+=c.transferred_chemical_j;
        }
        row["heat_paths"]["enclosure"][id]["apertures"]={{"area_m2",area},
            {"fracture_work_j",work},{"net_mass_kg",mass},
            {"net_energy_j",energy},{"net_chemical_j",chemical}};
    }
    struct GasBudget {
        double mass=0., energy=0., chemical=0., latent=0., oxygen=0., r3=0.,
            out_mass=0., out_energy=0., out_chemical=0., out_oxygen=0.,
            weighted_t=0., maximum_t=0., maximum_p=0.;
    };
    std::map<std::string,GasBudget> budgets;
    for (std::size_t i=0; i<diagnostics.gas.size(); ++i) {
        const auto& id=scenario.gas_compartments[i].id;
        const auto& g=diagnostics.gas[i];
        auto& b=budgets[id.starts_with("inside-")?"pores":
                       id.starts_with("air-")?"exterior":"chamber"];
        b.mass+=g.mass_kg;b.energy+=g.energy_j;b.chemical+=g.chemical_j;
        b.latent+=g.latent_j;b.oxygen+=g.oxidizer_kg;b.r3+=g.released_energy_j;
        b.out_mass+=g.ambient_mass_out_kg;b.out_energy+=g.ambient_energy_out_j;
        b.out_chemical+=g.ambient_chemical_out_j;b.out_oxygen+=g.ambient_oxidizer_out_kg;
        b.weighted_t+=g.mass_kg*g.temperature_k;
        b.maximum_t=std::max(b.maximum_t,g.temperature_k);
        b.maximum_p=std::max(b.maximum_p,g.pressure_pa);
    }
    for (const auto& [id,b]:budgets)
        row["heat_paths"]["gas_domain_budgets"][id]={{"mass_kg",b.mass},
            {"energy_j",b.energy},{"chemical_j",b.chemical},{"latent_j",b.latent},
            {"oxygen_kg",b.oxygen},{"R3_j",b.r3},
            {"mass_weighted_c",b.mass>0.?b.weighted_t/b.mass-273.15:0.},
            {"max_c",b.maximum_t-273.15},{"max_pressure_pa",b.maximum_p},
            {"ambient_net_out_mass_kg",b.out_mass},{"ambient_net_out_energy_j",b.out_energy},
            {"ambient_net_out_chemical_j",b.out_chemical},{"ambient_net_out_oxygen_kg",b.out_oxygen}};
}
template<class Scenario, class Diagnostics>
void record_heat_paths(nlohmann::json& row, const Scenario& scenario, Simulation& sim,
                       const Diagnostics& diagnostics) {
    const auto& mesh = sim.thermal_mesh();
    const auto& fields = sim.thermal_states();
    record_boundary_paths(row,scenario,sim,diagnostics);
    const auto links = sim.thermal_link_states();
    struct Link { double conductance=0., power=0.; };
    std::map<std::string, Link> groups;
    for (std::size_t i=0; i<mesh.links.size(); ++i) {
        const auto& edge = mesh.links[i];
        if (edge.b < 0) continue;
        const auto& a = scenario.cells[mesh.volumes[edge.a].object].id;
        const auto& b = scenario.cells[mesh.volumes[edge.b].object].id;
        if (a == b || (!selected_heat_path(a) && !selected_heat_path(b))) continue;
        auto& group = groups[a + " -> " + b];
        const double g = links[i].conductance_w_per_k;
        group.conductance += g;
        group.power += g * (fields[edge.a].temperature_k-fields[edge.b].temperature_k);
    }
    for (const auto& [key, group] : groups)
        row["heat_paths"]["solid_links"][key] = {
            {"conductance_w_k",group.conductance},{"power_a_to_b_w_snapshot",group.power}};
    struct Film { double conductance=0., power=0., temperature=0., area=0.; };
    std::map<std::string, Film> films;
    for (const auto& patch : mesh.gas_patches) {
        const auto& id = scenario.cells[mesh.volumes[patch.volume].object].id;
        if (!selected_heat_path(id)) continue;
        const auto& solid = fields[patch.volume];
        const double t = diagnostics.gas[patch.compartment].temperature_k;
        const double g = gas_contact_conductance(patch,t,solid.temperature_k,solid.damage);
        auto& film = films[id];
        film.conductance += g; film.power += g*(t-solid.temperature_k);
        film.temperature += g*t; film.area += patch.surface_area_m2;
    }
    for (const auto& [key, film] : films)
        row["heat_paths"]["gas_films"][key] = {{"conductance_w_k",film.conductance},
            {"power_into_solid_w_snapshot",film.power},{"area_m2",film.area},
            {"gas_weighted_c",film.conductance>0. ? film.temperature/film.conductance-273.15 : 0.}};
    for (const std::string id : {"B10","B17","B18"}) {
        double r3=0., gas_energy=0., oxygen=0., out_heat=0., out_latent=0.;
        std::vector<bool> inside(scenario.gas_compartments.size());
        for (std::size_t i=0; i<inside.size(); ++i) {
            inside[i] = scenario.gas_compartments[i].id.starts_with("inside-"+id+"-");
            if (!inside[i]) continue;
            r3 += diagnostics.gas[i].released_energy_j;
            gas_energy += diagnostics.gas[i].energy_j;
            oxygen += diagnostics.gas[i].oxidizer_kg;
        }
        for (std::size_t i=0; i<scenario.gas_channels.size(); ++i) {
            const auto& channel = scenario.gas_channels[i];
            const int sign = int(inside[channel.from]) - (channel.to>=0 ? int(inside[channel.to]) : 0);
            out_heat += sign*diagnostics.channels[i].transferred_energy_j;
            out_latent += sign*diagnostics.channels[i].transferred_latent_j;
        }
        row["heat_paths"]["internal_gas"][id] = {{"R3_j",r3},{"sensible_j",gas_energy},
            {"oxygen_kg",oxygen},{"net_out_sensible_j",out_heat},{"net_out_latent_j",out_latent}};
    }
    for (std::size_t i=0; i<fields.size(); ++i) {
        const auto& config = scenario.cells[mesh.volumes[i].object];
        if (!selected_heat_path(config.id)) continue;
        const auto& state = fields[i];
        if (!config.is_battery) {
            row["heat_paths"]["shell_volumes"][config.id].push_back({{"volume",i},
                {"c",state.temperature_k-273.15},
                {"reference_capacity_j_k",mesh.volumes[i].capacity_j_per_k}});
            continue;
        }
        row["heat_paths"]["contents_volumes"][config.id].push_back({{"volume",i},
            {"c",state.temperature_k-273.15},{"R1",state.damage},
            {"R2_w",state.chemical_power_w},{"charge_j",state.precursor_charge_energy_j},
            {"available_kg",available_precursor_mass(state)}});
    }
}
} // namespace battery::calibration
