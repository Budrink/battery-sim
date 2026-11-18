#include "battery_native/chemistry/conversion.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace battery;
void require(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
void close(double a,double b,double tol,const char* why){require(std::abs(a-b)<=tol,why);}
int main(){try {
    ConversionLaw p;p.enabled=true;p.mass_kg=1.;p.full_charge_energy_j=1000.;
    p.internal_short_enabled=p.internal_short_shared_cell=p.internal_short_degradation_limited=true;
    p.internal_short_onset=.1;p.internal_short_full=.3;p.internal_short_time_s=.2;
    ThermalState s;s.healthy_charged_kg=s.activated_kg=1.;s.precursor_charge_energy_j=1000.;
    require(discharge_accessible_short(p,s,1e6)==0.,"Intact stock discharged");
    s.healthy_charged_kg=.8;s.degraded_mass_kg=.2;
    close(internal_short_accessible_energy(p,s),200.,1e-12,"R1 accessibility");
    close(internal_short_hazard_rate(p,s,1.,1.),.5,1e-12,"Mass-normalized hazard");
    const double q=discharge_accessible_short(p,s,1e6);
    close(q,200.,1e-12,"Short spent protected reserve");
    require(s.healthy_charged_kg==.8 && s.activated_kg==1.,"Electrical short changed material inventory");
    close(s.precursor_charge_energy_j+q,1000.,1e-12,"Electrical energy closure");
    s.healthy_charged_kg=.7;s.degraded_mass_kg=.3;
    close(internal_short_accessible_energy(p,s),100.,1e-12,"Subsequent R1 failed to unlock charge");
    double h=0.,active=advance_short_hazard(h,1.,2.,1.);
    close(active,.5,1e-15,"Within-step event time");require(h==1.,"Breakdown latch");
    require(advance_short_hazard(h,1.,0.,.5)==.5,"Latched path closed on depleted stock");
    double subdivided=0.;h=0.;for(int i=0;i<100;++i)subdivided+=advance_short_hazard(h,1.,2.,.01);
    close(subdivided,active,1e-14,"Hazard depends on time partition");
    int triggered=0;double mean=0.;constexpr int count=100000;
    for(int i=0;i<count;++i){const double z=internal_short_threshold(internal_short_cell_key("B10",i));
        require(z>0. && std::isfinite(z),"Invalid exponential draw");mean+=z;triggered+=z<=.7;}
    close(double(triggered)/count,-std::expm1(-.7),.006,"Wrong event probability distribution");
    close(mean/count,1.,.012,"Wrong mean hazard threshold");
    std::cout<<"100000 thresholds: mean="<<mean/count<<" P(H<=.7)="<<double(triggered)/count<<'\n';
    const double target=internal_short_threshold(internal_short_cell_key("B10",42));
    require(target==internal_short_threshold(internal_short_cell_key("B10",42)),"Seed not reproducible");
    require(target!=internal_short_threshold(internal_short_cell_key("B17",42)),"Cells share a random draw");
    s.healthy_charged_kg=.6;s.degraded_mass_kg=.4;s.precursor_charge_energy_j=900.;
    const double rate=internal_short_hazard_rate(p,s,1.,1.);
    for(int n:{2,7,64,257}){auto tile=s;tile.healthy_charged_kg/=n;tile.degraded_mass_kg/=n;tile.precursor_charge_energy_j/=n;
        close(n*internal_short_hazard_rate(p,tile,1./n,1.),rate,2e-14,"Mesh-dependent event rate");}
    // R1-only feeding, zero R2: exact total inventory, balanced arbitrary split steps.
    p.degradation_rate_per_s=.4;p.degradation_reference_k=300.;p.degradation_activation_j_per_mol=0.;
    p.reaction_rate_per_s=0.;p.net_heat_j_per_kg=0.;
    for(double dt:{.005,.02,.1,1.})for(double charging:{0.,.1,10.})for(double phi:{0.,.5,1.}) {
        ThermalState v;v.temperature_k=300.;v.healthy_charged_kg=v.activated_kg=.7;
        v.reactant_kg=.3;v.precursor_charge_energy_j=800.;
        const double bound=internal_short_accessible_bound(p,v,dt,1.)+p.full_charge_energy_j*charging*dt;
        advance_material_inventory(p,v,dt,1.,charging,phi);
        const double actual=internal_short_accessible_energy(p,v);
        require(actual<=bound+1e-10,"Accessible reserve bound underestimated R1/charging");
        if(charging==0.)close(actual,bound,1e-10,"Frozen R1 availability bound not tight");
    }
    for(double dt:{.04,.02,.01,.005}) {
        ThermalState v;v.temperature_k=300.;v.healthy_charged_kg=v.activated_kg=1.;v.precursor_charge_energy_j=1000.;
        v.internal_short_threshold=1.;double heat=0.,event=-1.;
        for(int i=0;i<int(std::lround(4./dt));++i) {
            for(int stage=0;stage<2;++stage){
                const double gate=internal_short_gate(p,v.degraded_mass_kg);
                const double a=advance_short_hazard(v.internal_short_hazard,1.,internal_short_hazard_rate(p,v,1.,1.),dt*.5);
                if(a>0. && event<0.)event=(i+.5*stage)*dt+dt*.5-a;
                heat+=discharge_accessible_short(p,v,a*gate/p.internal_short_time_s);
                if(stage==0)advance_material_inventory(p,v,dt,1.,0.,1.);
            }
        }
        close(v.precursor_charge_energy_j+heat,1000.,1e-9,"Split inventory loses energy");
        close(v.healthy_charged_kg,std::exp(-1.6),3e-14,"Short changed protected R1 trajectory");
        // Independent midpoint quadrature for the first-event integrated hazard.
        double integral=0.;const int quadrature=100000;
        for(int j=0;j<quadrature;++j){const double t=event*(j+.5)/quadrature,D=-std::expm1(-.4*t);
            integral+=D*internal_short_gate(p,D)/p.internal_short_time_s*event/quadrature;}
        const double error=std::abs(integral-1.);
        require(error<.2*dt*dt,"Event timing exceeds quadratic refinement envelope");
        std::cout<<"dt="<<dt<<" event="<<event<<" hazard_error="<<error<<" remaining_J="<<v.precursor_charge_energy_j<<'\n';
    }
    std::cout<<"Accessible stock, hazard distribution, mesh/time partition and energy checks pass\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
