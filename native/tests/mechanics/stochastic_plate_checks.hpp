#pragma once
#include "battery_native/mechanics/stochastic_plate.hpp"
#include "battery_native/mechanics/rupture_random.hpp"
#include <array>

struct RandomPlate {
    double opened[3]{}, hazards[3]{}, load[3]{2.,2.,2.};
    std::uint64_t events[3]{}, seed=1;
    double fraction=.005, weakening=.5;
    int size()const{return 3;}
    double open(int i)const{return opened[i];}
    double hazard(int i)const{return hazards[i];}
    double threshold(int i)const{return area_event_exponential(pixel_mix(seed^pixel_mix(i)),events[i],0);}
    double event_rate(int i)const{
        if(opened[i]>=1.)return 0.;
        const double neighbor=std::max(i>0?opened[i-1]:0.,i<2?opened[i+1]:0.);
        return std::max(0.,load[i]/neighbor_barrier(neighbor,weakening)-1.)*(1.-opened[i])/
               std::min(fraction,1.-opened[i]);
    }
    void add_hazard(int i,double h){hazards[i]+=h;}
    void fire(int i,int){hazards[i]=std::max(0.,hazards[i]-threshold(i));++events[i];opened[i]=std::min(1.,opened[i]+fraction);}
};
void stochastic_plate_regression() {
    // First-event lookahead is exact under the same frozen-load law, including
    // already accumulated clocks. Neighbour acceleration cannot precede it.
    for(int seed=0;seed<1000;++seed)for(double dt:{.0001,.001,.01}) {
        RandomPlate p;p.seed=seed;
        for(int i=0;i<p.size();++i)p.hazards[i]=.3*p.threshold(i);
        bool due=false;
        for(int i=0;i<p.size();++i)
            due|=fracture_event_due(p.event_rate(i),p.hazard(i),p.threshold(i),dt);
        advance_stochastic_plate(p,dt);
        require(due==(p.events[0]+p.events[1]+p.events[2]>0),"Fracture lookahead missed/invented an event");
    }
    require(!fracture_event_due(0.,1.,1.,1.),"Unloaded due clock causes feedback passes");
    require(fracture_event_due(2.,.8,1.,.11),"Accumulated clock ignored");
    require(!fracture_event_due(2.,.8,1.,.09),"Overpressure alone causes feedback passes");
    RandomPlate coarse,fine;
    advance_stochastic_plate(coarse,.7);
    for(int i=0;i<700;++i)advance_stochastic_plate(fine,.001);
    for(int i=0;i<3;++i){
        require(coarse.opened[i]==fine.opened[i] && coarse.events[i]==fine.events[i],
                "Stochastic plate depends on time partition at frozen pressure");
        require(std::abs(coarse.hazards[i]-fine.hazards[i])<1e-10,"Time partition changed cumulative hazard");
    }
    auto unloaded=coarse;for(auto& l:unloaded.load)l=0.;
    advance_stochastic_plate(unloaded,100.);
    for(int i=0;i<3;++i)require(unloaded.opened[i]==coarse.opened[i],"Unloaded crack grows/heals");
    int ruptured=0;double near=0.,control=0.;constexpr int count=20000;
    for(int n=0;n<count;++n){
        RandomPlate p;p.seed=n;p.fraction=1.;p.weakening=0.;
        p.load[0]=3.;p.load[1]=p.load[2]=.9;
        advance_stochastic_plate(p,.2);ruptured+=p.events[0]>0;
        require(p.opened[1]==0. && p.opened[2]==0.,"Subthreshold pressure ruptured a patch");
        RandomPlate a,b;a.seed=b.seed=n;a.load[0]=b.load[0]=0.;
        a.opened[0]=b.opened[0]=1.;b.weakening=0.;
        advance_stochastic_plate(a,.1);advance_stochastic_plate(b,.1);
        near+=a.opened[1];control+=b.opened[1];
    }
    const double observed=double(ruptured)/count,expected=-std::expm1(-.4);
    require(std::abs(observed-expected)<.012,"First-event probability differs from 1-exp(-lambda*t)");
    require(near>1.8*control,"An open neighbour does not increase rupture probability");
    require(coarse.opened[0]!=coarse.opened[1] || coarse.opened[1]!=coarse.opened[2],
            "Independent patches opened identically");
    std::cout<<"stochastic plate: P="<<observed<<" expected="<<expected<<" neighbour ratio="<<near/control<<'\n';

    auto make=[](std::uint64_t seed=1,double cost=0.){
        auto s=fixture();auto base=s.gas_channels[0];s.gas_channels.clear();
        for(int i=0;i<9;++i){auto ch=base;ch.id="stochastic-"+std::to_string(i);ch.shell_thermal_volume=i;
            ch.opening.whole_plate=ch.opening.stochastic_front=true;ch.opening.rupture_seed=seed;
            ch.opening.fracture_energy_j_per_m2=cost;s.gas_channels.push_back(ch);}
        return s;
    };
    auto run=[](const Scenario& s,double cap,int tile){
        auto mesh=build_thermal_mesh(s);CudaSolver solver(s,mesh,tile);RuntimeParameters runtime;
        for(double t=0;t<.1-1e-12;){
            const auto before=solver.save_state();
            auto dt=solver.prepare_step(t,std::min(cap,.1-t),.4,runtime);
            require(dt>=std::min(cap,.1-t)-1e-12,"Stochastic waiting time forced outer microsteps");
            solver.discard_step();require(before==solver.save_state(),"Random plate proposal leaked clocks/state");
            require(dt==solver.prepare_step(t,std::min(cap,.1-t),.4,runtime),"Retry resampled random rupture");
            solver.commit_step();t+=dt;
        }
        auto result=solver.process_diagnostics();
        require(std::abs(result.thermal_residual_j)<1e-7 && std::abs(result.mass_residual_kg)<1e-13,
                "Stochastic fracture violates energy/mass balance");
        return result;
    };
    auto s=make();auto a=run(s,.02,64),b=run(s,.005,256),other=run(make(991),.02,128);
    bool different=false;
    for(int i=0;i<9;++i){
        require(std::abs(a.channels[i].opening_fraction-b.channels[i].opening_fraction)<1e-12,
                "CUDA stochastic rupture changes under step/block refinement");
        different|=a.channels[i].opening_fraction!=other.channels[i].opening_fraction;
    }
    require(different,"Seed has no effect on stochastic plate");
    auto paid=run(make(1,500.),.02,128);
    require(paid.fracture_work_j>0.,"Fracture work not paid");
    auto valve=make();
    valve.gas_compartments[0].initial_mass_kg=130000.*1e-6/(287.*300.);
    valve.gas_channels[4].opening.valve_radius_m=.001;
    valve.gas_channels[4].opening.valve_pressure_factor=.3;
    const auto vd=run(valve,.02,128);
    const double weak=std::acos(-1.)*1e-6/gas_channel_area(valve,valve.gas_channels[4]);
    require(vd.channels[4].opening_fraction>0. && vd.channels[4].opening_fraction<=weak+1e-12,
            "Stochastic valve ignored its weak region/matrix pressure thresholds");
    for(int i=0;i<9;++i)if(i!=4)require(vd.channels[i].opening_fraction==0.,"Subthreshold matrix tore with the valve");
    auto blocked=run(make(1,1e12),.02,128);
    for(const auto& ch:blocked.channels)require(ch.opening_fraction==0.,"Unaffordable fragment was opened");
    auto sub=make();for(auto& ch:sub.gas_channels)ch.opening_pressure_pa=2e5;
    for(const auto& ch:run(sub,.02,128).channels)require(ch.opening_fraction==0.,"Unloaded CUDA plate opened");
    Simulation continuous(s),resumed(s);continuous.step(.02);
    auto checkpoint=continuous.save_checkpoint("stochastic-plate-v1");
    resumed.restore_checkpoint(checkpoint,"stochastic-plate-v1");
    for(int i=0;i<5;++i){continuous.step(.01);resumed.step(.01);
        require(continuous.save_checkpoint("stochastic-plate-v1")==resumed.save_checkpoint("stochastic-plate-v1"),
                "Checkpoint lost rupture hazard or event counter");}
    std::cout<<"CUDA stochastic plate: dt, tiling, seed, rollback, restart and fracture work pass\n";
    // A rapidly venting plenum must unload the same plate BEFORE the next
    // batch, not spend an entire 100 ms at the initial supercritical pressure.
    mc_backend=batched_backend=true;
    auto coupled=make();
    coupled.gas_model.cuda_network_transport=true;
    coupled.gas_model.coupled_gas_films=true;
    coupled.gas_model.shell_pressure_average_s=5.;
    coupled.settings.minimum_dt_s=.005;
    for(auto& ch:coupled.gas_channels){ch.discharge_coefficient=.7;ch.opening.area_rate_per_s=20.;}
    auto cm=build_thermal_mesh(coupled);CudaSolver live(coupled,cm),restart(coupled,cm);RuntimeParameters rt;
    const auto saved=live.save_state();
    const double dt=live.prepare_step(0,.05,.4,rt);
    live.discard_step();require(saved==live.save_state(),"Coupled fracture stage leaked candidate RNG/state");
    require(dt==live.prepare_step(0,.05,.4,rt),"Coupled retry changed duration");live.commit_step();
    auto result=live.process_diagnostics();double opening=0;
    for(const auto& ch:result.channels)opening+=ch.opening_fraction/9;
    require(opening>0 && opening<.5,"Frozen pressure tore the whole plate before venting");
    require(result.gas[0].pressure_pa-result.gas[1].pressure_pa<50000.,"Coupled plenum did not unload");
    require(std::abs(result.thermal_residual_j)<1e-7 && std::abs(result.mass_residual_kg)<1e-13,
            "Coupled mechanics/transport breaks conservation");
    restart.restore_state(live.save_state());
    live.step(dt,.01,.4,rt);restart.step(dt,.01,.4,rt);
    require(live.save_state()==restart.save_state(),"Coupled continuation lost its random stream");
    std::cout<<"coupled plate: opening="<<opening<<" dt="<<dt<<" pressure unloading/rollback/restart PASS\n";
}
