// Fresh-start calibration telemetry; explicit checkpoint restart is a conditioned diagnostic.
// A separate search driver owns candidate contracts, scoring and early rejection.
#include "battery_native/scenario_io.hpp"
#include "battery_native/run_configuration.hpp"
#include "battery_native/simulation/simulation.hpp"
#include "battery_native/chemistry/conversion.hpp"
#include "battery_native/mechanics/fracture_mesh.hpp"
#include "battery_native/mechanics/shell_opening.hpp"
#include "battery_native/mechanics/stochastic_plate.hpp"
#include <nlohmann/json.hpp>
#include <chrono>
#include <cmath>
#include <csignal>
#include <iostream>
#include <fstream>
#include <limits>
#include <map>
#include "calibration_heat_paths.hpp"
#include "frozen_gas.hpp"

using namespace battery;
using J = nlohmann::json;
namespace {
volatile std::sig_atomic_t interrupted = 0;
void interrupt(int) { interrupted = 1; }
}
int main(int argc, char** argv) {
    try {
        if (argc < 3)throw std::runtime_error("SCENARIO END_S [--heat-paths] [--global-endpoint SYMBOLIC MAX_STAGES STRATA] [--global-accuracy FACTOR]");
        bool heat_paths=false;std::string snapshot_directory,checkpoint_directory,resume_checkpoint,contract_bytes;
        unsigned cold_batch_steps=64;
        std::vector<double> snapshot_times{0.,100.,1650.,1755.,1765.,1775.,1790.,1830.,1950.,2100.,2140.,2200.};
        std::size_t next_snapshot=0;
        auto s = load_run(argv[1], {}); // same physical configuration as the GUI
        for(int i=3;i<argc;++i) {
            const std::string arg=argv[i];
            if(arg=="--heat-paths")heat_paths=true;
            else if(arg=="--cold-batch-steps" && i+1<argc) {
                const int count=std::stoi(argv[++i]);
                if(count<1 || count>64)throw std::runtime_error("Cold publication batch must be 1..64");
                cold_batch_steps=static_cast<unsigned>(count);
            }
            else if(arg=="--snapshots" && i+1<argc)snapshot_directory=argv[++i];
            else if(arg=="--checkpoints" && i+1<argc)checkpoint_directory=argv[++i];
            else if(arg=="--resume-checkpoint" && i+1<argc)resume_checkpoint=argv[++i];
            else if(arg=="--global-accuracy" && i+1<argc)s.gas_model.global_endpoint_accuracy_factor=std::stod(argv[++i]);
            else if(arg=="--global-endpoint" && i+3<argc) {
                const std::string symbolic=argv[++i];
                if(setenv("BATTERY_GLOBAL_ENDPOINT_SYMBOLIC",symbolic.c_str(),1))throw std::runtime_error("Cannot set explicit symbolic path");
                s.gas_model.global_endpoint_max_stages=std::stoi(argv[++i]);
                s.gas_model.global_endpoint_strata=std::stoi(argv[++i]);
            }
            else throw std::runtime_error("Unknown diagnostic argument "+arg);
        }
        s.settings.duration_s = std::stod(argv[2]);
        Simulation sim(s);
        sim.set_thermal_monte_carlo(true);
        sim.set_colored_kawasaki(true);
        if(!checkpoint_directory.empty() || !resume_checkpoint.empty()) {
            std::ifstream f(argv[1],std::ios::binary);contract_bytes.assign(std::istreambuf_iterator<char>(f),{});
            if(contract_bytes.empty())throw std::runtime_error("Cannot read checkpoint physics contract");
        }
        if(!checkpoint_directory.empty())std::filesystem::create_directories(checkpoint_directory);
        if(!resume_checkpoint.empty()) {
            std::ifstream f(resume_checkpoint,std::ios::binary);std::string bytes(std::istreambuf_iterator<char>(f),{});
            if(bytes.empty())throw std::runtime_error("Cannot read checkpoint");
            sim.restore_checkpoint(bytes,contract_bytes);
            while(next_snapshot<snapshot_times.size() && snapshot_times[next_snapshot]<=sim.time_s()+1e-8)++next_snapshot;
        }
        std::signal(SIGTERM, interrupt);
        std::signal(SIGINT, interrupt);
        const auto start = std::chrono::steady_clock::now();
        const auto& mesh = sim.thermal_mesh();
        const auto frozen_mass=build_mass_mesh(s,mesh);
        if(!snapshot_directory.empty())std::filesystem::create_directories(snapshot_directory);
        // Diagnostic geometry only; does not change the solver or its step.
        const auto fracture = build_fracture_mesh(s, mesh);
        std::map<std::pair<int,int>, const FracturePixel*> pixel_geometry;
        for (const auto& p : fracture.pixels) pixel_geometry[{p.object,p.local}] = &p;
        std::vector<std::vector<FractureBinding>> pixel_bindings(fracture.pixels.size());
        for (const auto& b : fracture.bindings) pixel_bindings[b.pixel].push_back(b);
        auto sample = [&] {
            const auto d = sim.process_diagnostics();
            std::vector<ShellDamageState> shell_damage;
            std::vector<double> shell_pressure;
            sim.download_shell_load_observation(shell_damage,shell_pressure);
            const auto& field = sim.thermal_states();
            const auto& observed = sim.cell_temperature_observation().mean_k();
            J row{{"time_s", sim.time_s()},
                  {"wall_s", std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()},
                  {"solver_steps", sim.step_count()},
                  {"minimum_regular_step_s",sim.profile().minimum_regular_step_s},
                  {"gas_window_s",sim.profile().gas_last_reaction_step_s},
                  {"gas_reaction_intervals",sim.profile().gas_last_reaction_intervals},
                  {"split_step_retries",sim.profile().split_step_retries},
                  {"floor_bounded_retries",sim.profile().floor_bounded_retries},
                  {"gas_transport_passes", sim.profile().fracture_gas_passes},
                  {"thermal_residual_j", d.thermal_residual_j}, {"chemical_residual_j", d.chemical_residual_j},
                  {"mass_residual_kg", d.mass_residual_kg}, {"oxygen_residual_kg", d.oxidizer_residual_kg},
                  {"mc_saturated_visits_last_window", sim.profile().gas_last_mc_saturated_visits},
                  {"gas_global_endpoint_max_stages",s.gas_model.global_endpoint_max_stages},
                  {"gas_global_endpoint_strata",s.gas_model.global_endpoint_strata},
                  {"gas_global_endpoint_accuracy_factor",s.gas_model.global_endpoint_accuracy_factor},
                  {"gas_endpoint_draws",s.gas_model.kawasaki_map_draws},
                  {"gas_endpoint_iterations_last_window",sim.profile().gas_endpoint_iterations}};
            std::vector<double> protected_mass(s.cells.size()), free_mass(s.cells.size()), degraded(s.cells.size());
            std::vector<double> charge(s.cells.size()), free_charge(s.cells.size());
            std::vector<double> short_heat(s.cells.size()), short_power(s.cells.size());
            std::vector<double> sterile(s.cells.size()), remaining(s.cells.size());
            std::vector<double> liquid(s.cells.size()), evaporated(s.cells.size()), condensed(s.cells.size());
            std::vector<double> r2_mass(s.cells.size()), r2_gas(s.cells.size());
            for (std::size_t v=0; v<field.size(); ++v) {
                const int o=mesh.volumes[v].object;
                if (!s.cells[o].is_battery) continue;
                protected_mass[o]+=field[v].healthy_charged_kg;
                free_mass[o]+=available_precursor_mass(field[v]);
                degraded[o]+=field[v].degraded_mass_kg;
                charge[o]+=field[v].precursor_charge_energy_j;
                sterile[o]+=field[v].sterilized_chemical_j;
                remaining[o]+=conversion_chemical(s.cells[o].conversion,field[v]);
                free_charge[o]+=s.cells[o].conversion.internal_short_degradation_limited
                    ?internal_short_accessible_energy(s.cells[o].conversion,field[v])
                    :available_charge_energy(s.cells[o].conversion,field[v]);
                const double fraction=mesh.volumes[v].capacity_j_per_k/s.cells[o].heat_capacity_j_per_k;
                short_heat[o]+=internal_short_released(s.cells[o].conversion,field[v],fraction);
                short_power[o]+=internal_short_power(s.cells[o].conversion,field[v],fraction,1.);
                liquid[o]+=field[v].liquid_kg;evaporated[o]+=field[v].evaporated_kg;
                condensed[o]+=field[v].condensed_kg;r2_mass[o]+=field[v].r2_reacted_kg;
                r2_gas[o]+=field[v].r2_generated_gas_kg;
            }
            for (std::size_t i=0;i<s.cells.size();++i) {
                if(s.cells[i].conversion.internal_short_shared_cell) {
                    const auto& c=s.cells[i].conversion;double gate=0.;
                    for(int v=mesh.object_offsets[i];v<mesh.object_offsets[i+1];++v) {
                        const double f=mesh.volumes[v].capacity_j_per_k/s.cells[i].heat_capacity_j_per_k;
                        gate+=f*internal_short_gate(c,field[v].degraded_mass_kg/(c.mass_kg*f));
                    }
                    const auto& first=field[mesh.object_offsets[i]];
                    const bool active=!c.internal_short_degradation_limited ||
                        first.internal_short_hazard>=first.internal_short_threshold;
                    short_power[i]=active?(c.internal_short_degradation_limited?free_charge[i]:charge[i])*gate/c.internal_short_time_s:0.;
                }
                if (s.cells[i].is_battery) {
                    const auto& c=sim.cells()[i];
                    row["batteries"][s.cells[i].id]={{"c",c.temperature_k-273.15},
                        {"contents_capacity_j_k",c.heat_capacity_j_per_k},{"contents_stored_j",c.stored_energy_j},
                        {"observed_c",observed[i]-273.15},{"max_c",c.max_temperature_k-273.15},
                        {"R2_j",c.released_energy_j-short_heat[i]},{"R2_w",c.chemical_power_w},
                        {"internal_short_j",short_heat[i]},{"internal_short_w",short_power[i]},
                        {"short_hazard",field[mesh.object_offsets[i]].internal_short_hazard},
                        {"short_threshold",field[mesh.object_offsets[i]].internal_short_threshold},
                        {"sterilized_chemical_j",sterile[i]},{"chemical_remaining_j",remaining[i]},
                        {"protected_kg",protected_mass[i]},{"available_kg",free_mass[i]},
                        {"degraded_kg",degraded[i]},{"charge_j",charge[i]},{"available_charge_j",free_charge[i]},
                        {"liquid_kg",liquid[i]},{"evaporated_kg",evaporated[i]},{"condensed_kg",condensed[i]},
                        {"R2_reacted_kg",r2_mass[i]},{"R2_generated_gas_kg",r2_gas[i]}};
                }
                if (!s.cells[i].shell_contents_id.empty())
                    row["shells_c"][s.cells[i].id]=observed[i]-273.15;
            }
            double r3=0., fuel=0., oxygen=0., maxp=0., area=0.;
            double min_volume=std::numeric_limits<double>::infinity();
            for(const auto& g:d.gas) {
                r3+=g.released_energy_j;fuel+=g.chemical_j;oxygen+=g.oxidizer_kg;
                maxp=std::max(maxp,g.pressure_pa);
                min_volume=std::min(min_volume,g.free_volume_m3);
            }
            for(const auto& c:d.channels) area+=c.effective_area_m2;
            // A fracture pixel opens its weak valve intersection first.
            std::map<int, double> valve_area, cap_area;
            for (const auto& p : d.fracture_pixels) {
                const auto found = pixel_geometry.find({p.object,p.local});
                if (found == pixel_geometry.end()) continue;
                const auto& g = *found->second;
                valve_area[p.object] += g.area * std::min(p.opening_fraction,g.weak_fraction);
                cap_area[p.object] += g.area * std::max(0.,p.opening_fraction-g.weak_fraction);
            }
            for (std::size_t o=0;o<s.cells.size();++o) {
                if (s.cells[o].shell_contents_id.empty()) continue;
                double opening=-1., transferred=0., flow=0., pressure=0., delta_p=0.;
                double effective=0.;
                double heat_out=0., chemical_out=0.;
                for (std::size_t i=0;i<s.gas_channels.size();++i) {
                    const auto& ch=s.gas_channels[i];
                    if (ch.shell_object!=int(o)) continue;
                    const auto& state=d.channels[i];
                    if (state.opened_s>=0. && (opening<0. || state.opened_s<opening)) opening=state.opened_s;
                    transferred+=state.transferred_kg;flow+=state.mass_flow_kg_s;
                    heat_out+=state.transferred_energy_j;chemical_out+=state.transferred_chemical_j;
                    effective+=state.effective_area_m2;
                    pressure=std::max(pressure,d.gas[ch.from].pressure_pa);
                    delta_p=std::max(delta_p,d.gas[ch.from].pressure_pa-
                        (ch.to>=0?d.gas[ch.to].pressure_pa:ch.outside_pressure_pa));
                }
                if (pressure>0.) row["venting"][s.cells[o].id]={
                    {"first_open_s",opening},{"net_out_kg",transferred},{"net_flow_kg_s",flow},
                    {"transferred_energy_j",heat_out},{"transferred_chemical_j",chemical_out},
                    {"inside_max_pa",pressure},{"delta_p_max_pa",delta_p},
                    {"open_area_m2",effective},{"valve_open_m2",valve_area[o]},
                    {"other_rupture_m2",cap_area[o]}};
            }
            // Reconstruct the local constitutive load at the committed observation.
            // Not the previous step's hazard and NOT pressure anywhere else on the cap.
            std::map<std::pair<int,int>,double> opened;
            for (const auto& p:d.fracture_pixels) opened[{p.object,p.local}]=p.opening_fraction;
            for (std::size_t i=0;i<fracture.pixels.size();++i) {
                const auto& p=fracture.pixels[i];
                const auto& id=s.cells[p.object].id;
                if (!(p.weak_fraction>0.) ||
                    (id!="B10:case:+z" && id!="B17:case:+z" && id!="B18:case:+z")) continue;
                double load=0., instant=0., averaged=0., resistance=0., thermal=0., adjacent=0.;
                for (const auto& b:pixel_bindings[i]) {
                    const auto& ch=s.gas_channels[b.channel];
                    const double dp=d.gas[ch.from].pressure_pa-
                        (ch.to>=0?d.gas[ch.to].pressure_pa:ch.outside_pressure_pa);
                    const double filtered=s.gas_model.shell_pressure_average_s>0. ?
                        shell_pressure[ch.from]-(ch.to>=0?shell_pressure[ch.to]:ch.outside_pressure_pa):dp;
                    const double weight=b.area/p.area;
                    const double damage=shell_damage[b.thermal].thermal;
                    const double threshold=ch.opening_pressure_pa*shell_remaining_barrier(damage);
                    instant+=weight*dp;averaged+=weight*filtered;thermal+=weight*damage;
                    resistance+=weight/threshold;
                    load+=weight*std::min(dp,filtered)/threshold;
                }
                const double opening=opened[{p.object,p.local}];
                for (int n:p.neighbors) if(n>=0) {
                    const auto& other=fracture.pixels[n];
                    adjacent=std::max(adjacent,opened[{other.object,other.local}]);
                }
                const auto& law=s.gas_channels[p.channel].opening;
                const double weak=opening<p.weak_fraction?p.weak_factor:1.;
                const double neighbor=law.stochastic_front?neighbor_barrier(adjacent,law.neighbor_weakening):1.;
                const double ratio=load/(weak*neighbor);
                row["valve_pixels"][id].push_back({
                    {"pixel",p.local},{"valve_area_m2",p.area*p.weak_fraction},
                    {"opening_fraction",opening},{"weak_fraction",p.weak_fraction},
                    {"thermal_damage",thermal},{"neighbor_factor",neighbor},
                    {"delta_p_pa",instant},{"average_delta_p_pa",averaged},
                    {"effective_threshold_pa",weak*neighbor/resistance},
                    {"load_ratio",ratio},{"weak_part_exhausted",opening>=p.weak_fraction}});
            }
            row.update(J{{"R3_j",r3},{"gas_fuel_j",fuel},{"oxygen_kg",oxygen},
                         {"max_pressure_pa",maxp},{"all_open_channel_area_m2",area},
                         {"min_free_volume_m3",d.gas.empty()?0.:min_volume}});
            for(std::size_t i=0;i<s.heating_protocols.size();++i) {
                const auto& h=sim.heating_protocol_states()[i];
                row["heaters"][s.heating_protocols[i].id]={{"power_w",h.commanded_power_w},
                    {"cutoff_s",h.cutoff_time_s},{"sensor_c",h.previous_temperature_k-273.15}};
            }
            if(std::abs(d.thermal_residual_j)>.01 || std::abs(d.chemical_residual_j)>.01 ||
               std::abs(d.mass_residual_kg)>1e-8 || std::abs(d.oxidizer_residual_kg)>1e-8)
                throw std::runtime_error("Calibration ledger guard");
            // Expensive host-side detail is opt-in and sampled, never part of a solver step.
            // Constitutive powers are snapshots, not integrated Kawasaki fluxes.
            if (heat_paths && sim.time_s() >= 1650.) {
                calibration::record_heat_paths(row, s, sim, d);
                calibration::record_gas_paths(row, s, d, shell_pressure);
            }
            if(!resume_checkpoint.empty())row["conditioned_restart"]=resume_checkpoint;
            std::cout<<row.dump()<<std::endl;
            while((!snapshot_directory.empty() || !checkpoint_directory.empty()) && next_snapshot<snapshot_times.size() && sim.time_s()+1e-8>=snapshot_times[next_snapshot]) {
                const auto target=std::to_string(int(snapshot_times[next_snapshot++]));
                if(!snapshot_directory.empty())save_frozen_gas(s,sim,frozen_mass,argv[1],std::filesystem::path(snapshot_directory)/("snapshot-target-"+target+".json"));
                if(!checkpoint_directory.empty()) {
                    const auto path=std::filesystem::path(checkpoint_directory)/("checkpoint-target-"+target+".bin");
                    if(std::filesystem::exists(path))throw std::runtime_error("Refuse to overwrite checkpoint "+path.string());
                    const auto bytes=sim.save_checkpoint(contract_bytes);std::ofstream f(path,std::ios::binary);
                    f.write(bytes.data(),bytes.size());if(!f)throw std::runtime_error("Cannot write checkpoint");
                }
            }
        };
        sample();double next=sim.time_s()+5.;
        while(!sim.finished() && !interrupted) {
            // Only host publication batching changes. Physical steps, heater
            // feedback, observations and ledgers remain inside the GPU batch.
            // Preserve the existing fine publication cadence around the burst.
            const unsigned count=sim.time_s()<1650.?cold_batch_steps:16;
            if(!sim.advance_batch(count,s.settings.duration_s)) throw std::runtime_error("Batch stopped prematurely");
            if(sim.time_s()>=next) {sample();next=sim.time_s()+(sim.time_s()>=1650.?1.:5.);}
        }
        sample();
        std::cout<<J{{"status",interrupted?"interrupted":"completed"},{"time_s",sim.time_s()}}.dump()<<std::endl;
        return interrupted?2:0;
    } catch(const std::exception& e) {
        std::cout<<J{{"status","failed"},{"error",e.what()}}.dump()<<std::endl;
        std::cerr<<e.what()<<'\n';return 1;
    }
}
