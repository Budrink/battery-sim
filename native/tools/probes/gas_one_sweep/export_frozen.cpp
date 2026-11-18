// Read-only snapshots of the production gas adapter inputs. No fitted physics.
#include "battery_native/run_configuration.hpp"
#include "battery_native/simulation/simulation.hpp"
#include "battery_native/chemistry/conversion.hpp"
#include "battery_native/gas/transport/mass_mesh.hpp"
#include <nlohmann/json.hpp>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <chrono>
using namespace battery;
using J=nlohmann::json;
int main(int argc,char**argv) { try {
    if(argc<4) throw std::runtime_error("CONTRACT OUTPUT_DIRECTORY TIME_S [TIME_S ...]");
    const auto s=load_run(argv[1],{});
    Simulation sim(s);
    const auto& mesh=sim.thermal_mesh();
    const auto mass=build_mass_mesh(s,mesh);
    std::filesystem::create_directories(argv[2]);
    const auto started=std::chrono::steady_clock::now();
    for(int arg=3;arg<argc;++arg) {
        const double target=std::stod(argv[arg]);
        if(target<sim.time_s()) throw std::runtime_error("Times must increase");
        while(sim.time_s()<target-1e-9)
            if(!sim.step(std::min(s.settings.max_dt_s,target-sim.time_s())))
                throw std::runtime_error("Simulation stopped before snapshot");
        const auto d=sim.process_diagnostics();
        const auto& solid=sim.thermal_states();
        J j={{"time_s",sim.time_s()},{"source_contract",argv[1]},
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
                    :v.capacity_j_per_k;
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
        j["wall_s"]=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
        const auto path=std::filesystem::path(argv[2])/(std::string("snapshot-")+argv[arg]+".json");
        if(std::filesystem::exists(path))throw std::runtime_error("Refusing snapshot overwrite");
        std::ofstream f(path);f<<j.dump()<<'\n';if(!f)throw std::runtime_error("Snapshot write failed");
        std::cout<<path<<" nodes="<<d.gas.size()<<" edges="<<d.channels.size()<<" wall="<<j["wall_s"]<<std::endl;
    }
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
