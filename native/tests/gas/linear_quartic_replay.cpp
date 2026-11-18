#include "battery_native/simulation/simulation.hpp"
#include "battery_native/gas/mixing/gas_thermal_contact.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace battery;
void require(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
Scenario fixture(double dt,double c4) {
    Scenario s;s.settings.duration_s=2.;s.settings.max_dt_s=dt;s.settings.minimum_dt_s=.005;
    s.gas_model.split_transport=s.gas_model.cuda_kawasaki_transport=s.gas_model.cuda_batched_transport=true;
    s.gas_model.cuda_network_transport=s.gas_model.coupled_gas_films=true;
    s.gas_model.joint_gas_surface_mixing=true;
    s.gas_model.colored_kawasaki_transport=s.gas_model.implicit_network_mixing=true;
    s.gas_model.averaged_network_transport=true;
    s.gas_model.kawasaki_map_bank_partitions=0;
    s.gas_model.coupled_transport_interval_s=dt;s.gas_model.reference_temperature_k=300.;
    CellConfig c;c.id="wall";c.is_battery=false;c.dimensions_m={.01,.1,.1};
    c.heat_capacity_j_per_k=1.;c.conductivity_w_per_m_k={1.,1.,1.};
    c.thermal_divisions={1,1,1};c.initial_temperature_k=300.;s.cells.push_back(c);
    s.ports.push_back({"surface",c.id,0,"contact","+x",.01,{.005,0,0},{1,0,0},{.1,.1}});
    GasCompartment g;g.id="gas";g.initial_mass_kg=1./s.gas_model.cv_j_per_kg_k;
    g.initial_temperature_k=1500.;g.volume_m3=g.initial_mass_kg*287.*1500./1e5;s.gas_compartments.push_back(g);
    GasContact p;p.port_id="surface";p.compartment=0;p.has_heat_exchange=true;
    p.h_w_per_m2_k=.5;p.quartic_heat_transfer_w_per_m2_k4=c4;s.gas_contacts.push_back(p);
    return s;
}
// Independent high-resolution RK4 oracle for two finite equal capacities.
double oracle(double c4) {
    auto rhs=[&](double ts) {const double tg=1800.-ts;
        return .01*(.5*(tg-ts)+c4*(std::pow(tg,4)-std::pow(ts,4)));};
    double ts=300.;const double dt=1e-5;
    for(int i=0;i<200000;++i){const double a=rhs(ts),b=rhs(ts+.5*dt*a),c=rhs(ts+.5*dt*b),d=rhs(ts+dt*c);ts+=dt*(a+2*b+2*c+d)/6.;}
    return ts;
}
int main(){try {
    for(double c4:{0.,2e-10,2e-8}) {
        double previous=1e100;
        for(double dt:{.02,.01,.005}) {
            const auto s=fixture(dt,c4);Simulation sim(s);double heat=0.,residual=0.;
            while(!sim.finished()) {
                sim.step();for(double q:sim.last_gas_film_heat_j())heat+=q;
                const auto d=sim.process_diagnostics();residual=std::max(residual,std::abs(d.thermal_residual_j));
                require(d.gas[0].temperature_k>=300.-1e-8 && d.gas[0].temperature_k<=1500.+1e-8,"Gas maximum principle");
                require(sim.cells()[0].temperature_k>=300.-1e-8 && sim.cells()[0].temperature_k<=1500.+1e-8,"Wall maximum principle");
            }
            const double ts=sim.cells()[0].temperature_k,exact=oracle(c4),error=std::abs(ts-exact);
            require(error<=previous+1e-7,"No temporal convergence");previous=error;
            require(residual<1e-7 && std::abs(heat-(ts-300.))<1e-7,"Film energy not conserved");
            if(dt==.005)require(error<.25,"Nonlinear film accuracy at minimum physical step");
            std::cout<<"c4="<<c4<<" dt="<<dt<<" wall="<<ts<<" oracle="<<exact<<" error="<<error<<" ledger="<<residual<<'\n';
        }
    }
    for(int kind=0;kind<4;++kind){auto s=fixture(.01,2e-10);auto& p=s.gas_contacts[0];
        if(kind==0)p.h_w_per_m2_k=-1.;
        if(kind==1)p.quartic_heat_transfer_w_per_m2_k4=-1.;
        if(kind==2)p.quartic_heat_transfer_w_per_m2_k4=NAN;
        if(kind==3)p.has_connectivity=true;
        bool rejected=false;try{build_thermal_mesh(s);}catch(const std::exception&){rejected=true;}
        require(rejected,"Invalid constitutive coefficients accepted");
    }
    auto pure=fixture(.01,2e-10);pure.gas_contacts[0].h_w_per_m2_k=0.;build_thermal_mesh(pure);
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
