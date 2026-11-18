#pragma once
#include "battery_native/gas/transport/mass_mesh.hpp"
#include "battery_native/thermal/constitutive.hpp"
#include <filesystem>
#include <fstream>
inline void save_frozen_gas(const battery::Scenario& s,const battery::Simulation& sim,
    const battery::MassMesh& mass,const std::string& contract,const std::filesystem::path& path) {
    using namespace battery;using J=nlohmann::json;
    const auto& mesh=sim.thermal_mesh();
        const auto d=sim.process_diagnostics();
        const auto& solid=sim.thermal_states();
        J j={{"time_s",sim.time_s()},{"source_contract",contract},
             {"cv",s.gas_model.cv_j_per_kg_k},{"R",s.gas_model.specific_r_j_per_kg_k},
             {"directional_inertia",s.gas_model.directional_inertia},
             {"scope","fixed gas geometry and inventories; chemistry/films/rupture not advanced"},
             {"nodes",J::array()},{"edges",J::array()}};
        for(std::size_t i=0;i<d.gas.size();++i) {
            const auto& g=d.gas[i]; double capacity=0.;
            const int t=mass.bindings[i].thermal_volume;
            if(t>=0) {
                const auto& v=mesh.volumes[t]; const auto& c=s.cells[v.object];
                capacity=c.conversion.enabled
                    ?conversion_capacity(c.conversion,solid[t],v.capacity_j_per_k,v.capacity_j_per_k/c.heat_capacity_j_per_k)
                    :v.capacity_j_per_k*capacity_factor(c.heat_capacity_law,solid[t].temperature_k,solid[t].damage);
            }
            j["nodes"].push_back({{"id",s.gas_compartments[i].id},{"mass",g.mass_kg},
                {"energy",(capacity+s.gas_model.cv_j_per_kg_k*g.mass_kg)*g.temperature_k},
                {"volume",g.free_volume_m3},{"solid_capacity",capacity},{"chemical",g.chemical_j},
                {"oxidizer",g.oxidizer_kg},{"vapor",g.vapor_kg},{"latent",g.latent_j}});
        }
        for(std::size_t i=0;i<s.gas_channels.size();++i) {
            const auto& e=s.gas_channels[i];const auto& c=d.channels[i];
            j["edges"].push_back({{"id",e.id},{"a",e.from},{"b",e.to},
                {"area",c.open?c.effective_area_m2:0.},{"cd",e.discharge_coefficient},
                {"hydraulic_resistance_factor",e.hydraulic_resistance_factor},{"stencil_weight",e.stencil_weight}});
        }
        j["thermal_residual_j"]=d.thermal_residual_j;
        j["mass_residual_kg"]=d.mass_residual_kg;
        j["gas_window_s"]=sim.profile().gas_last_reaction_step_s;
        j["minimum_regular_step_s"]=sim.profile().minimum_regular_step_s;
        j["global_endpoint_max_stages"]=s.gas_model.global_endpoint_max_stages;
        j["global_endpoint_strata"]=s.gas_model.global_endpoint_strata;
        j["global_endpoint_accuracy_factor"]=s.gas_model.global_endpoint_accuracy_factor;
        j["endpoint_draws"]=s.gas_model.kawasaki_map_draws;
        if(std::filesystem::exists(path))throw std::runtime_error("Refusing snapshot overwrite");
        std::ofstream f(path);f<<j.dump()<<'\n';if(!f)throw std::runtime_error("Snapshot write failed");
}
