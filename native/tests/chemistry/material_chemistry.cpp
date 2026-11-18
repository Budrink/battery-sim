#include "battery_native/chemistry/conversion.hpp"
#include "battery_native/electrical/joule.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
using namespace battery;
void require(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
void close(double a,double b,double tolerance,const char* why){require(std::abs(a-b)<=tolerance,why);}
ConversionLaw law(double r,double b) {
    ConversionLaw p;p.enabled=true;p.mass_kg=1.;p.net_heat_j_per_kg=200000.;
    p.degradation_reference_k=p.reaction_reference_k=300.;p.degradation_rate_per_s=r;p.reaction_rate_per_s=b;
    p.degradation_activation_j_per_mol=p.reaction_activation_j_per_mol=0.;return p;
}
ThermalState initial() {
    ThermalState s;s.temperature_k=300.;s.reactant_kg=.6;s.activated_kg=.3;s.residue_kg=.1;
    s.healthy_charged_kg=.2;s.precursor_charge_energy_j=45000.;return s;
}
void charge_is_not_degradation() {
    auto p=law(0.,0.);ThermalState s;s.temperature_k=300.;s.reactant_kg=1.;
    p.precursor_yield=.01;GasModel g;
    const double old=conversion_chemical(p,s);
    const double heat=advance_conversion(p,g,s,1.,10.,1.,0.,.1);refresh_conversion(p,s,1.,1.);
    close(s.healthy_charged_kg,1-std::exp(-1.),1e-15,"Charging inventory is wrong");
    require(heat==0. && s.damage==0. && s.residue_kg==0.,"Charging creates degradation or heat outside I2R");
    close(charge_capacity_fraction(p,s,1.),1.,1e-15,"Charging reduces capacity");
    close(conversion_chemical(p,s)-old,s.electrical_chemical_input_j,1e-10,"Charge work is not stored");
    ElectricalLaw e;e.product_conductivity_ratio=.2;
    close(electrical_mixture_factor(e,p,s.reactant_kg,s.activated_kg,s.residue_kg,1.,s.healthy_charged_kg),1.,1e-15,"Charging raises base mixture resistance");
}
void degradation_ages_charged_material() {
    auto p=law(.1,0.);p.precursor_yield=.25;auto s=initial();const double energy=conversion_chemical(p,s);
    const double heat=advance_conversion(p,{},s,1.,2.,1.,0.);refresh_conversion(p,s,1.,1.);
    close(s.degraded_mass_kg,.8*(1-std::exp(-.2)),1e-15,"R1 fails to degrade healthy charged material");
    close(charge_capacity_fraction(p,s,1.),.8*std::exp(-.2),1e-15,"R1 capacity loss is incorrect");
    require(heat==0. && s.generated_gas_kg==0.,"R1 releases heat/gas");
    close(conversion_chemical(p,s)+s.sterilized_chemical_j,energy,1e-10,"R1 loses chemical ledger");
    ElectricalLaw e;e.product_conductivity_ratio=.2;
    auto before=initial();
    require(electrical_mixture_factor(e,p,s.reactant_kg,s.activated_kg,s.residue_kg,1.,s.healthy_charged_kg)<
        electrical_mixture_factor(e,p,before.reactant_kg,before.activated_kg,before.residue_kg,1.,before.healthy_charged_kg),"R1 does not reduce conductivity");
}
void exact_flow_and_ledgers() {
    for(double r:{0.,1e-12,.1,1.,100.})for(double c:{0.,1e-12,.1,1.,100.})
    for(double b:{0.,1e-12,.1,1.,100.})for(double phi:{0.,.27,1.}) {
        auto p=law(r,b);auto one=initial(),many=one;const double before=conversion_chemical(p,one);
        auto flow=advance_material_inventory(p,one,.7,1.,c,phi);
        double reacted=flow.reacted_kg,released=flow.released_j;
        one.residue_kg+=reacted;
        close(one.reactant_kg+one.activated_kg+one.residue_kg,1.,2e-14,"Exact mass ledger");
        close(conversion_chemical(p,one)+one.sterilized_chemical_j+released,
            before+one.electrical_chemical_input_j,2e-8,"Exact chemical/electrical ledger");
        require(one.healthy_charged_kg<=one.activated_kg+1e-14 && one.degraded_mass_kg<=.8+1e-14,"Inventory bounds");
        require(one.precursor_charge_energy_j+1e-9>=p.net_heat_j_per_kg*one.healthy_charged_kg,"Unpaid healthy charged stock");
        for(int i=0;i<100;++i) {
            const auto part=advance_material_inventory(p,many,.007,1.,c,phi);many.residue_kg+=part.reacted_kg;
        }
        for(auto pair:{std::pair{one.reactant_kg,many.reactant_kg},{one.activated_kg,many.activated_kg},
                       {one.healthy_charged_kg,many.healthy_charged_kg},{one.degraded_mass_kg,many.degraded_mass_kg},
                       {one.residue_kg,many.residue_kg}})close(pair.first,pair.second,2e-13,"Frozen-rate flow depends on dt partition");
        close(one.precursor_charge_energy_j,many.precursor_charge_energy_j,1e-7,"Stored electrical energy depends on dt partition");
    }
}
void r2_only_and_quenching() {
    auto p=law(0.,1.);p.gas_yield=.3;p.gas_chemical_fraction=.4;auto s=initial();
    advance_conversion(p,{},s,1.,1.,1.,0.);refresh_conversion(p,s,1.,1.);
    require(s.generated_gas_kg>0. && s.released_energy_j>0.,"R2 produces no heat/gas");
    require(s.damage==0. && s.degraded_mass_kg==0.,"R2 mislabeled as R1 degradation");
    p.reaction_activation_j_per_mol=150000.;p.reaction_reference_k=400.;
    require(completion_rate(p,300.)<completion_rate(p,400.)*1e-6,"Cooling does not suppress R2");
}
void intact_charge_requires_r1() {
    for (double charging : {0., .8}) {
        auto p=law(0.,1e8);p.gas_yield=.3;p.gas_chemical_fraction=.4;
        ThermalState s;s.temperature_k=900.;s.reactant_kg=.6;
        s.activated_kg=s.healthy_charged_kg=.4;
        s.precursor_charge_energy_j=p.net_heat_j_per_kg*.4;
        const double energy=conversion_chemical(p,s);
        for(int i=0;i<10;++i) advance_conversion(p,{},s,1.,.1,1.,i*.1,charging);
        refresh_conversion(p,s,1.,1.);
        // Native FMA may leave a few picajoules when subtracting paid reserve.
        // Keep exact zero mass/gas; energy tolerance scales only with roundoff.
        const double roundoff=32*std::numeric_limits<double>::epsilon()*
                              (energy+s.electrical_chemical_input_j);
        require(s.r2_reacted_kg==0. && s.generated_gas_kg==0. && std::abs(s.released_energy_j)<=roundoff,
                "R2 bypassed R1 in intact charged material");
        require(s.chemical_power_w==0. && s.runaway_started_s<0.,"Protected charge reported as runaway");
        require(available_precursor_mass(s)==0. && available_charge_energy(p,s)==0.,
                "Charging made an immediately accessible precursor");
        close(conversion_chemical(p,s),energy+s.electrical_chemical_input_j,1e-9,"Protected charge ledger");
    }
}
void gated_charged_chain_analytic() {
    for(double b:{0.,.1,1.,1e8}) {
        auto p=law(.1,b);p.precursor_yield=.42;
        ThermalState s;s.temperature_k=300.;s.activated_kg=s.healthy_charged_kg=1.;
        s.precursor_charge_energy_j=p.net_heat_j_per_kg;
        const double dt=2.,healthy=std::exp(-.1*dt);
        const double accessible=.42*.1*decay_feed(.1,b,dt);
        const double reacted=b>0 ? .42*(1-healthy)-accessible : 0.;
        auto flow=advance_material_inventory(p,s,dt,1.,0.,.42);
        close(s.healthy_charged_kg,healthy,1e-15,"R2 consumed protected stock");
        close(available_precursor_mass(s),accessible,1e-15,"R1-fed R2 differs from analytic chain");
        close(flow.reacted_kg,reacted,1e-15,"Wrong R1-gated reaction integral");
        close(flow.released_j,2*p.net_heat_j_per_kg*reacted,1e-9,"Intrinsic + paid reaction energy");
        close(available_charge_energy(p,s),p.net_heat_j_per_kg*accessible,1e-9,"Accessible electric reserve");
    }
    // An aged battery may start with available precursor and react with R1 off.
    auto p=law(0.,2.);auto s=initial();const double protected_stock=s.healthy_charged_kg;
    auto flow=advance_material_inventory(p,s,1.,1.,0.,.42);
    close(flow.reacted_kg,.1*(-std::expm1(-2.)),1e-15,"Initial aged precursor cannot react");
    require(s.healthy_charged_kg==protected_stock,"Aged precursor consumed intact charge");
}
void access_limited_r1() {
    for (double tau : {0., .1, 30., 300.}) for (double raw : {0., 1e-12, .1, 100., 1e300}) {
        auto p=law(raw, .4);p.degradation_access_time_s=tau;
        const double rate=degradation_rate(p,300.);
        require(std::isfinite(rate) && rate>=0., "Nonfinite limited R1");
        if (tau==0.) require(rate==raw,"Zero tau changes old kinetics");
        else require(rate<=1./tau,"R1 exceeds access ceiling");
        if(raw==0.) require(rate==0.,"Ceiling enables disabled R1");
        if(raw<1e100) close(rate,raw/(1.+tau*raw),1e-14,"Wrong harmonic law");
    }
    for(double phi : {.42,.65,1.}) {
        auto p=law(100.,.4);p.degradation_access_time_s=30.;
        auto one=initial(),many=one;
        const double start=conversion_chemical(p,one), h=healthy_mass(one),dt=120.;
        const double r=100./3001.;
        auto flow=advance_material_inventory(p,one,dt,1.,0.,phi);one.residue_kg+=flow.reacted_kg;
        close(healthy_mass(one),h*std::exp(-r*dt),1e-14,"Limited R1 analytic stock");
        close(available_precursor_mass(one),.1*std::exp(-.4*dt)+phi*r*h*decay_feed(r,.4,dt),
              1e-14,"Limited R1/R2 analytic feed");
        close(conversion_chemical(p,one)+one.sterilized_chemical_j+flow.released_j,
              start,1e-8,"Limited R1 energy ledger");
        close(one.reactant_kg+one.activated_kg+one.residue_kg,1.,1e-14,"Limited R1 mass ledger");
        for(int i=0;i<1200;++i) {
            auto part=advance_material_inventory(p,many,.1,1.,0.,phi);many.residue_kg+=part.reacted_kg;
        }
        close(healthy_mass(one),healthy_mass(many),1e-13,"Limited R1 dt dependence");
        close(available_precursor_mass(one),available_precursor_mass(many),1e-13,"Limited feed dt dependence");
    }
}
void independent_short() {
    auto p=law(.2,.01);p.internal_short_enabled=true;
    p.internal_short_onset=.2;p.internal_short_full=.4;p.internal_short_time_s=.3;
    p.initial_charged_fraction=1.;
    for(double d:{0.,.2,.3,.4,.8}) for(double r:{0.,1e-8,.2,100.}) for(double dt:{.005,.2,3.}) {
        const double h=1.-d;
        double numeric=0.;const int n=20000;
        for(int i=0;i<n;++i)numeric+=internal_short_gate(p,d+h*(-std::expm1(-r*dt*(i+.5)/n)))*dt/n/p.internal_short_time_s;
        close(internal_short_exposure(p,d,h,r,dt),numeric,2e-6,"ISC gate integral differs from quadrature");
    }
    for(double b:{0.,.01,100.}) for(double phi:{0.,.42,1.}) {
        p.reaction_rate_per_s=b;p.precursor_yield=phi;
        ThermalState one;one.temperature_k=300.;one.activated_kg=one.healthy_charged_kg=1.;
        one.precursor_charge_energy_j=p.net_heat_j_per_kg;auto many=one;
        const double before=conversion_chemical(p,one);
        advance_conversion(p,{},one,1.,3.,1.,0.);
        for(int i=0;i<600;++i)advance_conversion(p,{},many,1.,.005,1.,i*.005);
        const double expected=p.net_heat_j_per_kg*std::exp(-internal_short_exposure(p,0.,1.,.2,3.));
        close(one.precursor_charge_energy_j,expected,1e-8,"ISC reservoir is not analytic exponential");
        close(many.precursor_charge_energy_j,expected,1e-7,"ISC depends on time partition");
        close(one.degraded_mass_kg,many.degraded_mass_kg,1e-12,"ISC changed R1 damage");
        close(one.r2_reacted_kg,many.r2_reacted_kg,1e-12,"ISC changed chemical supply");
        close(conversion_chemical(p,one)+one.sterilized_chemical_j+one.released_energy_j,before,1e-8,"ISC/R2 double counted energy");
        close(one.reactant_kg+one.activated_kg+one.residue_kg,1.,1e-14,"ISC changed mass");
        close(internal_short_released(p,one,1.),p.net_heat_j_per_kg-expected,1e-8,"ISC diagnostic inventory");
        require(one.generated_gas_kg==0. && one.generated_gas_chemical_j==0.,"ISC created fuel or gas");
    }
    // R2 cannot discharge a healthy battery in the new mode, even when fast.
    p.degradation_rate_per_s=0.;p.reaction_rate_per_s=1e8;
    ThermalState intact;intact.temperature_k=300.;intact.activated_kg=intact.healthy_charged_kg=1.;
    intact.precursor_charge_energy_j=p.net_heat_j_per_kg;
    advance_conversion(p,{},intact,1.,100.,1.,0.);
    require(intact.released_energy_j==0. && intact.precursor_charge_energy_j==p.net_heat_j_per_kg,"Intact insulation leaks");
    // External charging remains paid; discharge reopens healthy charge capacity.
    p.reaction_rate_per_s=0.;p.precursor_yield=.42;
    auto charged=initial();charged.degraded_mass_kg=.5;
    const double energy=conversion_chemical(p,charged);
    for(int i=0;i<200;++i)advance_conversion(p,{},charged,1.,.01,1.,i*.01,.1);
    require(charged.electrical_chemical_input_j>0.,"Recharging disabled");
    close(conversion_chemical(p,charged)+charged.sterilized_chemical_j+charged.released_energy_j,
          energy+charged.electrical_chemical_input_j,1e-7,"External work counted twice");
    require(charged.precursor_charge_energy_j+1e-8>=p.net_heat_j_per_kg*charged.healthy_charged_kg,"Unpaid healthy charged mass");
}
void decoupled_energy_and_capacity() {
    for(bool shorted:{false,true}) for(double q:{0.,2e5,9e5}) for(double electric:{0.,123456.}) {
        auto p=law(.2,.7);p.net_heat_j_per_kg=q;p.full_charge_energy_j=electric;
        p.reactant_cp=720.;p.activated_cp=1300.;p.residue_cp=800.;
        p.internal_short_enabled=shorted;p.internal_short_onset=.1;p.internal_short_full=.3;
        p.internal_short_time_s=.2;p.initial_charged_fraction=.8;p.precursor_yield=.42;
        ThermalState s;s.temperature_k=300.;s.reactant_kg=.2;s.activated_kg=s.healthy_charged_kg=.8;
        s.precursor_charge_energy_j=.8*electric;
        close(conversion_capacity(p,s,2000.,1.),2000.,1e-10,"SOC changed initial heat capacity");
        const auto start=conversion_chemical(p,s);
        for(int i=0;i<200;++i)advance_conversion(p,{},s,1.,.01,1.,i*.01,.1);
        close(conversion_chemical(p,s)+s.sterilized_chemical_j+s.released_energy_j,
              start+s.electrical_chemical_input_j,1e-6,"Independent electric/chemical ledger");
        close(s.electrical_chemical_input_j,electric*s.precursor_from_charge_kg,1e-7,"Charging uses chemical price");
        close(s.reactant_kg+s.activated_kg+s.residue_kg,1.,1e-12,"Independent-energy mass balance");
    }
    auto p=law(0.,0.);p.full_charge_energy_j=123456.;p.reactant_cp=720.;p.activated_cp=1300.;
    p.internal_short_enabled=true;p.internal_short_onset=.1;p.internal_short_full=.2;
    ThermalState s;s.temperature_k=300.;s.activated_kg=1.;s.healthy_charged_kg=.8;
    s.degraded_mass_kg=.2;s.precursor_charge_energy_j=.8*p.full_charge_energy_j;
    const auto cap=conversion_capacity(p,s,2000.,1.);const auto reserve=s.precursor_charge_energy_j;
    const double heat=advance_conversion(p,{},s,1.,3.,1.,0.);
    close(conversion_capacity(p,s,2000.,1.),cap,1e-10,"ISC altered heat capacity");
    close(heat,reserve*(-std::expm1(-3./p.internal_short_time_s)),1e-8,"Independent ISC analytic energy");
    p.internal_short_enabled=false;s={};s.temperature_k=300.;s.reactant_kg=1.;
    advance_conversion(p,{},s,1.,3.,1.,0.,.4);
    close(conversion_capacity(p,s,2000.,1.),2000.,1e-10,"Charging altered heat capacity");
    const double bounded=charging_rate_within_budget(p,10.,1.,.2,1.,17.);
    require(bounded*p.full_charge_energy_j*.2<=17.+1e-12,"Independent price bypassed work budget");
    std::cout<<"Independent electric/chemical energy, SOC-neutral capacity and paid charging pass\n";
}
int main(int argc,char** argv){try {
    decoupled_energy_and_capacity();
    independent_short();
    access_limited_r1();
    if(argc==2 && std::string(argv[1])=="--access-only") {
        std::cout<<"R1 access ceiling: analytic feed, mass/energy and time partition pass\n";
        return 0;
    }
    charge_is_not_degradation();degradation_ages_charged_material();exact_flow_and_ledgers();r2_only_and_quenching();
    intact_charge_requires_r1();gated_charged_chain_analytic();
    std::cout<<"Separated charging/R1/R2: exact flow, neutral aging, capacity, resistance and ledgers pass\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
