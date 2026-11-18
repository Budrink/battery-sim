#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <cstdlib>
// Full-geometry transport sensitivity. Frozen capacities/openings, no chemistry,
// heater, films, exterior reservoirs or radiation. Not a coupled calibration.
#include "battery_native/thermal/thermal_mesh.hpp"
#include "battery_native/gas/transport/cuda_gas_transport.hpp"
#include <cuda_runtime.h>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <chrono>
#include <numeric>
#include <map>
using namespace battery;
void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<class T>struct Buf{T*p;size_t n;Buf(size_t n):n(n){check(cudaMalloc(&p,n*sizeof(T)));}~Buf(){cudaFree(p);}void put(const std::vector<T>&v){check(cudaMemcpy(p,v.data(),n*sizeof(T),cudaMemcpyHostToDevice));}std::vector<T>get(){std::vector<T>v(n);check(cudaMemcpy(v.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));return v;}};
double run_case(double exposure){
 const double dt=.005,duration=.025;const unsigned seed=97531;
 setenv("BATTERY_GAS_REGION_SIZE","2",1);setenv("BATTERY_GAS_REGION_ADAPTIVE","1",1);
 setenv("BATTERY_GAS_REGION_FINITE_STAGES","1",1);setenv("BATTERY_GAS_REGION_MECHANICAL_ONLY","1",1);
 setenv("BATTERY_GAS_REGION_MIXING","deferred",1);setenv("BATTERY_GAS_FREE_SWEEPS","1",1);
 setenv("BATTERY_GAS_FREE_METHOD","parcel",1);setenv("BATTERY_GAS_FREE_QUIET","1",1);
 std::ostringstream encoded;encoded<<std::setprecision(17)<<exposure;setenv("BATTERY_GAS_FREE_EXPOSURE_S",encoded.str().c_str(),1);
 Scenario s;auto&m=s.gas_model;
 m.split_transport=m.cuda_kawasaki_transport=m.cuda_batched_transport=m.cuda_network_transport=m.averaged_network_transport=m.colored_kawasaki_transport=true;
 m.kawasaki_map_bank_partitions=0;m.kawasaki_seed=seed;m.mixing_diffusivity_m2_s=m.mixing_flow_fraction=m.thermal_stirring_coefficient=0.;
 CellConfig cell;cell.id="inert";cell.is_battery=false;cell.dimensions_m={.01,.01,.01};cell.heat_capacity_j_per_k=1.;s.cells.push_back(cell);
 double volumes[4]{1e-4,1e-8,1e-8,1e-3},pressures[4]{2e5,1.7e5,1.3e5,1e5},temperatures[4]{900,450,350,300};
 for(int i=0;i<4;++i){GasCompartment c;c.id="free-"+std::to_string(i);c.volume_m3=volumes[i];c.initial_temperature_k=temperatures[i];c.initial_mass_kg=pressures[i]*volumes[i]/(m.specific_r_j_per_kg_k*temperatures[i]);s.gas_compartments.push_back(c);}
 for(int i=0;i<3;++i){GasChannel c;c.id="passage-"+std::to_string(i);c.from=i;c.to=i+1;c.area_m2=5e-7;c.passage=true;s.gas_channels.push_back(c);}
 auto mesh=build_thermal_mesh(s);auto mass=build_mass_mesh(s,mesh);
 std::vector<ThermalState> solid(mesh.volumes.size());for(auto&v:solid){v.temperature_k=300.;v.stored_energy_j=300.;}
 std::vector<GasState> gas(4);std::vector<GasChannelState> channels(3);
 for(int i=0;i<4;++i){auto&g=gas[i];g.mass_kg=s.gas_compartments[i].initial_mass_kg;g.temperature_k=temperatures[i];g.free_volume_m3=volumes[i];g.pressure_pa=pressures[i];g.energy_j=m.cv_j_per_kg_k*g.mass_kg*(g.temperature_k-m.reference_temperature_k);g.chemical_j=g.mass_kg*1e5;g.oxidizer_kg=g.mass_kg*.2;g.vapor_kg=g.mass_kg*.1;g.latent_j=g.vapor_kg*2e5;}
 for(auto&c:channels){c.open=true;c.effective_area_m2=5e-7;}
 Buf<GasState>a(4),b(4);Buf<ThermalState>ts(solid.size());Buf<GasChannelState>cs(3);a.put(gas);ts.put(solid);cs.put(channels);
 CudaGasTransport solver(s,mesh,mass);auto start=std::chrono::steady_clock::now();
 for(int k=0;k<int(round(duration/dt));++k){solver.prepare(a.p,b.p,ts.p,cs.p,dt);solver.commit();std::swap(a.p,b.p);}check(cudaDeviceSynchronize());
 double wall=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();auto end=a.get();auto ec=cs.get();
 double residual[6]{},maximum[6]{};
 for(int i=0;i<4;++i){auto&g=gas[i];auto&e=end[i];
 double d[6]{e.mass_kg-g.mass_kg,e.energy_j-g.energy_j,e.chemical_j-g.chemical_j,e.oxidizer_kg-g.oxidizer_kg,e.vapor_kg-g.vapor_kg,e.latent_j-g.latent_j},ledger[6]{};
 for(int k=0;k<3;++k){double sign=k==i?-1.:k+1==i?1.:0.;auto&c=ec[k];double q[6]{c.transferred_kg,c.transferred_energy_j,c.transferred_chemical_j,c.transferred_oxidizer_kg,c.transferred_vapor_kg,c.transferred_latent_j};for(int f=0;f<6;++f)ledger[f]+=sign*q[f];}
 for(int f=0;f<6;++f){residual[f]+=d[f];maximum[f]=std::max(maximum[f],fabs(d[f]-ledger[f]));}}
 // Independent ODE: dm/dt=orifice(P,T), dE/dt=cp*T_upstream*dm/dt.
 // DOP853 rtol1e-8 and1e-11 endpoints agree to <5e-15 relative.
 // Reproduction: outlet-transport/free-sweep-candidate/chain_reference.py.
 const double reference_m[4]{7.587241897267911e-05,6.665988101956102e-09,5.548261938485621e-09,.0011630110030805794};
 const double reference_e[4]{67.8882515780839,.005964529680207164,.004964450333497641,350.22973930253073};
 double field_error=0.;
 for(int i=0;i<4;++i){double energy=end[i].energy_j+m.cv_j_per_kg_k*end[i].mass_kg*m.reference_temperature_k;
  field_error=std::max(field_error,std::max(fabs(end[i].mass_kg/reference_m[i]-1.),fabs(energy/reference_e[i]-1.)));}
 for(int f=0;f<6;++f){double tolerance=(f==0||f==3||f==4)?1e-12:1e-8;
  if(fabs(residual[f])>tolerance||maximum[f]>tolerance)throw std::runtime_error("Free chain conservation/face ledger failed");}
 double flow_error=fabs((end[3].mass_kg-gas[3].mass_kg)/(reference_m[3]-gas[3].mass_kg)-1.);
 if(field_error>.01)throw std::runtime_error("Free chain field error exceeds1%");
 std::cout<<"exposure="<<exposure<<" flow_error="<<flow_error<<" field_error="<<field_error<<" wall_s="<<wall<<'\n';return flow_error;
}
int main(){try{
 double coarse=run_case(1e-6),fine=run_case(2.5e-7);
 if(!(fine<.01&&fine<coarse*.5))throw std::runtime_error("Free chain throughput does not converge to independent ODE");
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
