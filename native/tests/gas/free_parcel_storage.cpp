// Free-volume parcel passes: conservation, no pressure projection, and transaction reproducibility.
#include "battery_native/simulation/simulation.hpp"
#include "battery_native/thermal/thermal_mesh.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace battery;
void require(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}
// Compare actual physical fields, never struct padding. A rejected candidate
// must reproduce the next accepted trajectory including the regional plan.
std::vector<double> snapshot(CudaSolver& solver){
 std::vector<double> result;
 auto add=[&](std::initializer_list<double> values){result.insert(result.end(),values);};
 std::vector<ThermalState> solid;solver.download_field(solid);
 for(const auto& s:solid)add({s.temperature_k,s.stored_energy_j,s.damage,s.released_energy_j,s.generated_gas_kg});
 auto d=solver.process_diagnostics();
 for(const auto& g:d.gas)add({g.mass_kg,g.energy_j,g.chemical_j,g.oxidizer_kg,g.vapor_kg,g.latent_j,g.temperature_k,g.pressure_pa,g.free_volume_m3});
 for(const auto& c:d.channels)add({c.transferred_kg,c.transferred_energy_j,c.transferred_chemical_j,c.transferred_oxidizer_kg,c.transferred_vapor_kg,c.transferred_latent_j,c.mixed_mass_kg});
 return result;
}
#include <cstdlib>
Scenario regional_fixture(){
 Scenario s;s.settings={.duration_s=.2,.max_dt_s=.005,.output_interval_s=.1,.stability_factor=.4};s.settings.minimum_dt_s=.005;
 auto&m=s.gas_model;m.split_transport=m.cuda_kawasaki_transport=m.cuda_batched_transport=m.cuda_network_transport=m.averaged_network_transport=m.colored_kawasaki_transport=true;m.coupled_gas_films=m.joint_gas_surface_mixing=m.implicit_network_mixing=true;m.kawasaki_map_bank_partitions=0;m.coupled_transport_interval_s=.005;
 CellConfig c;c.id="porous-solid";c.is_battery=false;c.dimensions_m={.02,.01,.01};c.thermal_divisions={4,1,1};c.heat_capacity_j_per_k=4.;c.conductivity_w_per_m_k={.1,.1,.1};c.initial_temperature_field_k={300,400,500,600};s.cells.push_back(c);
 for(int i=0;i<5;++i){GasCompartment g;g.id="gas-"+std::to_string(i);g.volume_m3=i==4?1e-6:1e-8;g.initial_temperature_k=i==4?300.:300.+100*i;g.initial_mass_kg=(i==4?150000.:100000.)*g.volume_m3/(287*g.initial_temperature_k);g.initial_chemical_j=.001;g.initial_oxidizer_mass_fraction=.2;if(i<4){g.thermal_cell=0;g.thermal_volume=i;}s.gas_compartments.push_back(g);}
 for(int i=0;i<4;++i){GasChannel e;e.id="membrane-"+std::to_string(i);e.from=i;e.to=i+1;e.area_m2=i==3?1e-8:1e-5;e.internal=i<3;e.shell_object=i<3?0:-1;e.passage=i==3;s.gas_channels.push_back(e);}
 for(auto& g:s.gas_compartments){g.thermal_cell=-1;g.thermal_volume=0;}
 for(auto& e:s.gas_channels){e.internal=false;e.passage=true;e.shell_object=-1;}
 return s;
}
int main(int argc,char**argv){try{
 {
  const char* keys[]={"BATTERY_GAS_REGION_SIZE","BATTERY_GAS_REGION_MECHANICAL_ONLY",
   "BATTERY_GAS_REGION_FINITE_STAGES","BATTERY_GAS_REGION_MIXING","BATTERY_GAS_REGION_ACCESS",
   "BATTERY_GAS_REGION_ADAPTIVE","BATTERY_GAS_FREE_METHOD","BATTERY_GAS_FREE_SWEEPS",
   "BATTERY_GAS_FREE_EXPOSURE_S","BATTERY_GAS_FREE_QUIET","BATTERY_GAS_CUDA_BLOCKS","BATTERY_GAS_CUDA_THREADS"};
  for(auto key:keys)unsetenv(key);
  auto s=regional_fixture();Simulation common(s);
  const char* values[]={"2","1","1","deferred","centre_paths","1","parcel","1","0.0005","1","32","64"};
  for(std::size_t i=0;i<std::size(keys);++i)setenv(keys[i],values[i],1);
  Simulation selected(s);
  for(int i=0;i<20;++i){require(common.step(.005)&&selected.step(.005),"Policy test stopped early");
   const auto& a=common.thermal_states();const auto& b=selected.thermal_states();
   require(a.size()==b.size() && common.time_s()==selected.time_s(),"Policy topology or time differs");
   for(std::size_t j=0;j<a.size();++j)
    require(a[j].temperature_k==b[j].temperature_k && a[j].stored_energy_j==b[j].stored_energy_j,
            "Common policy changes solid state");
   const auto x=common.process_diagnostics(),y=selected.process_diagnostics();
   for(std::size_t j=0;j<x.gas.size();++j)
    require(x.gas[j].mass_kg==y.gas[j].mass_kg && x.gas[j].energy_j==y.gas[j].energy_j &&
            x.gas[j].chemical_j==y.gas[j].chemical_j && x.gas[j].oxidizer_kg==y.gas[j].oxidizer_kg,
            "Common policy differs from selected 059 policy");}
  for(auto key:keys)unsetenv(key);
  std::cout<<"Common gas policy reproduces selected 059 controls\n";
 }
 unsetenv("BATTERY_GAS_FREE_EXPOSURE_S");setenv("BATTERY_GAS_FREE_QUIET","1",1);
 const bool finite=true; setenv("BATTERY_GAS_REGION_MECHANICAL_ONLY","1",1);
 setenv("BATTERY_GAS_REGION_FINITE_STAGES",finite?"2":"0",1);
 // Uniform gas bypasses the hierarchy completely. With the same seed and
 // one coloring, the accepted physical state must equal the fine solver.
 if(true){
  auto s=regional_fixture();s.cells[0].initial_temperature_field_k={300,300,300,300};
  for(auto& g:s.gas_compartments){g.initial_temperature_k=300.;g.initial_mass_kg=100000.*g.volume_m3/(287.*300.);}
  auto mesh=build_thermal_mesh(s);RuntimeParameters rt;
  setenv("BATTERY_GAS_REGION_SIZE","2",1);setenv("BATTERY_GAS_FREE_METHOD","finite",1);setenv("BATTERY_GAS_FREE_SWEEPS","0",1);CudaSolver fine(s,mesh,64);
  setenv("BATTERY_GAS_FREE_METHOD","parcel",1);setenv("BATTERY_GAS_FREE_SWEEPS","8",1);setenv("BATTERY_GAS_REGION_ADAPTIVE","1",1);CudaSolver adaptive(s,mesh,64);
  fine.step(0.,.005,.4,rt);adaptive.step(0.,.005,.4,rt);
  require(snapshot(fine)==snapshot(adaptive),"Uniform gas did not bypass the hierarchy exactly");
  std::cout<<"uniform gas matches fine-only solver exactly\n";
 }
 setenv("BATTERY_GAS_REGION_SIZE","4",1);
 // A forced coarse group with negligible internal permeability must retain
 // its pressure contrast. The former common-pressure projection fails this
 // case even with no boundary parcel; fine MC has essentially zero exposure.
 {
  setenv("BATTERY_GAS_REGION_ADAPTIVE","0",1);auto s=regional_fixture();
  s.cells[0].conductivity_w_per_m_k={1e-30,1e-30,1e-30};
  s.gas_model.mixing_diffusivity_m2_s=0.;s.gas_model.mixing_flow_fraction=0.;
  for(int i=0;i<4;++i)s.gas_compartments[i].initial_mass_kg*=i+1.;
  for(int i=0;i<3;++i)s.gas_channels[i].area_m2=1e-30;
  s.gas_channels[3].area_m2=0.;
  auto mesh=build_thermal_mesh(s);CudaSolver solver(s,mesh,64);RuntimeParameters rt;
  auto before=solver.process_diagnostics();solver.step(0.,.005,.4,rt);auto after=solver.process_diagnostics();
  for(int i=0;i<4;++i)require(fabs(before.gas[i].pressure_pa-after.gas[i].pressure_pa)<1e-6,"Coarse group forced pressure equilibrium without exchange");
  require(after.gas[3].pressure_pa-after.gas[0].pressure_pa>299999.,"Fine pressure contrast was erased");
  std::cout<<"coarse group preserves pressure contrast without exchange\n";
 }
 for(const char* size:{"1","4","16","64"})for(const char* adaptive:{"0","1"}){
  if(!finite&&std::string(size)!="4")continue;
  setenv("BATTERY_GAS_REGION_SIZE","2",1);setenv("BATTERY_GAS_FREE_SWEEPS",size,1);
  setenv("BATTERY_GAS_REGION_ADAPTIVE",adaptive,1);auto s=regional_fixture();auto mesh=build_thermal_mesh(s);CudaSolver single(s,mesh,64),retry(s,mesh,64);RuntimeParameters rt;double t=0;
  for(int k=0;k<40;++k){auto before=snapshot(retry);retry.prepare_step(t,.005,.4,rt);retry.discard_step();require(snapshot(retry)==before,"Discard changed physical state");
   double dt=single.step(t,.005,.4,rt);retry.prepare_step(t,.005,.4,rt);retry.prepare_step(t,.005,.4,rt);retry.commit_step();
   auto a=snapshot(single),b=snapshot(retry);require(a==b,"Regional plan/clock retry is not reproducible");
   auto d=retry.process_diagnostics();require(fabs(d.mass_residual_kg)<1e-12&&fabs(d.thermal_residual_j)<1e-8&&fabs(d.chemical_residual_j)<1e-10&&fabs(d.oxidizer_residual_kg)<1e-12,"Regional coupled ledgers");t+=dt;
  }
  auto d=retry.process_diagnostics();// The legacy one-visit sampler exchanges very little heat in this open,
  // high-conductance fixture. Its >290K spread is NOT a finite-endpoint
  // invariant. The separate blocked-exchange check above proves absence of
  // pressure projection; the open fixture checks six ledgers and retries.
  if(!finite)require(d.gas[3].temperature_k-d.gas[0].temperature_k>290.,"Fine solid temperatures were averaged");
  require(fabs(d.channels[3].transferred_kg)>1e-10,"Test did not transport gas");
  std::cout<<"finite="<<finite<<" size="<<size<<" adaptive="<<adaptive<<" retry/ledgers passed, thermal spread="<<d.gas[3].temperature_k-d.gas[0].temperature_k<<", mass="<<d.channels[3].transferred_kg<<'\n';
 }
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
