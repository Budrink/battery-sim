#include "battery_native/simulation/simulation.hpp"
#include "battery_native/chemistry/conversion.hpp"
#include "battery_native/io/checkpoint_io.hpp"
#include "battery_native/thermal/state_geometry.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace battery;
void require(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
void balance(const ProcessDiagnostics& d) {
    require(std::abs(d.mass_residual_kg)<1e-11,"R123 mass balance");
    require(std::abs(d.thermal_residual_j)<1e-7,"R123 sensible energy balance");
    require(std::abs(d.chemical_residual_j)<1e-7,"R123 chemical reserve balance");
    require(std::abs(d.oxidizer_residual_kg)<1e-11,"R123 oxygen balance");
}
Scenario fixture(double temperature=500.) {
    Scenario s;s.settings={.duration_s=2.,.max_dt_s=.01,.output_interval_s=.1,.stability_factor=.4};s.gas_model.reference_temperature_k=300.;
    s.gas_model.split_transport=s.gas_model.cuda_kawasaki_transport=true;
    s.gas_model.cuda_batched_transport=s.gas_model.cuda_network_transport=true;
    s.gas_model.averaged_network_transport=true;
    CellConfig c;c.id="B";c.dimensions_m={.02,.02,.02};c.thermal_divisions={1,1,1};
    c.heat_capacity_j_per_k=10.;c.initial_temperature_k=temperature;
    auto& p=c.conversion;p.enabled=true;p.mass_kg=.004;
    p.reactant_cp=p.activated_cp=p.residue_cp=1000.;
    // Synthetic fast-aging kinetics for tests, NOT fitted battery constants.
    p.degradation_rate_per_s=.02;p.degradation_reference_k=300.;p.degradation_activation_j_per_mol=20000.;
    p.reaction_rate_per_s=3.;p.reaction_reference_k=500.;p.reaction_activation_j_per_mol=120000.;
    p.net_heat_j_per_kg=200000.;p.initial_precursor_fraction=.4;
    p.gas_yield=.2;p.gas_yield_max=.6;p.gas_yield_temperature_per_k=.001;p.gas_yield_density_exponent=.3;
    p.gas_chemical_fraction=.25;p.gas_compartment=0;
    s.cells={c};GasCompartment g;g.id="inside";g.owner_cell=0;g.volume_m3=1e-6;
    g.initial_temperature_k=temperature;g.initial_mass_kg=101325*g.volume_m3/(287*temperature);
    g.reaction_rate_per_s=5.; // Even enabled R3 cannot burn without oxygen.
    s.gas_compartments={g};return s;
}
void initially_charged_is_not_aged() {
    auto scene=fixture(300.);auto& c=scene.cells[0].conversion;
    c.initial_precursor_fraction=0.;c.initial_charged_fraction=.8;
    c.activated_cp=1200.;scene.cells[0].thermal_divisions={3,3,3};
    Simulation sim(scene);balance(sim.process_diagnostics());
    double bc=0.,reserve=0.;
    for(const auto& v:sim.thermal_states()) {
        require(v.damage==0. && v.degraded_mass_kg==0.,"Initial charging is counted as degradation");
        require(std::abs(v.temperature_k-300.)<1e-10,"Initial charge creates sensible heat");
        bc+=v.healthy_charged_kg;reserve+=v.precursor_charge_energy_j;
    }
    require(std::abs(bc-.8*c.mass_kg)<1e-15,"Initial Bc inventory");
    require(std::abs(reserve-.8*c.mass_kg*c.net_heat_j_per_kg)<1e-10,"Initial charge reserve");
    sim.run_to_end();balance(sim.process_diagnostics());
    auto hot=fixture(500.);hot.cells[0].conversion.initial_precursor_fraction=.1;
    hot.cells[0].conversion.initial_charged_fraction=.7;
    Simulation reacting(hot);reacting.run_to_end();balance(reacting.process_diagnostics());
    hot.cells[0].conversion.initial_charged_fraction=.95;
    bool rejected=false;try {build_thermal_mesh(hot);}catch(const std::runtime_error&) {rejected=true;}
    require(rejected,"Overfull initial charged/aged inventory accepted");
}
void charged_r1_gate_cuda() {
    auto fresh=fixture(700.);auto& p=fresh.cells[0].conversion;
    p.initial_precursor_fraction=0.;p.initial_charged_fraction=1.;
    p.degradation_rate_per_s=0.;p.reaction_rate_per_s=1e8;p.reaction_activation_j_per_mol=0.;
    Simulation intact(fresh);
    require(intact.thermal_states()[0].chemical_power_w==0.,"CUDA reports protected energy as R2 power");
    intact.run_to_end();balance(intact.process_diagnostics());
    const auto& state=intact.thermal_states()[0];
    require(state.r2_reacted_kg==0. && state.released_energy_j==0. && state.runaway_started_s<0.,
            "CUDA R2 bypassed R1 in fresh charged cell");
    require(std::abs(state.healthy_charged_kg-p.mass_kg)<1e-15 &&
            std::abs(state.temperature_k-700.)<1e-9,"Protected stock/heat changed without R1");
    // Same-version restart is valid; old chemistry cannot be silently reinterpreted.
    const auto bytes=intact.save_checkpoint("r1-gate-test");
    Simulation restored(fresh);restored.restore_checkpoint(bytes,"r1-gate-test");
    balance(restored.process_diagnostics());
    CudaSolver device(fresh,build_thermal_mesh(fresh));
    auto old=device.save_state();const auto version=old.find("cuda-state-v6");
    require(version!=std::string::npos,"Missing chemistry checkpoint version");
    old.replace(version,13,"cuda-state-v4");
    old.resize(old.size()-sizeof(std::uint64_t));
    const auto hash=checkpoint::checksum(old.data(),old.size());
    old.append(reinterpret_cast<const char*>(&hash),sizeof(hash));
    bool rejected=false;try{device.restore_state(old);}
    catch(const std::runtime_error& e){rejected=std::string(e.what()).find("R1-gated")!=std::string::npos;}
    require(rejected,"Old R2-direct checkpoint accepted by R1-gated chemistry");
    for(bool r1:{false,true}) {
        auto invalid=fresh;
        if(r1) invalid.cells[0].conversion.degradation_rate_per_s=-1.;
        else invalid.cells[0].conversion.reaction_rate_per_s=-1.;
        rejected=false;try{build_thermal_mesh(invalid);}catch(const std::runtime_error&){rejected=true;}
        require(rejected,"Negative chemical rate accepted");
    }
    // Neutral fixed-temperature fixture: compare full CUDA chain to analytic
    // H -> phi*B -> products for both fresh charged and initially aged stock.
    for(double tau:{0.,30.})for(double raw:{0.,.1,100.})for(double b:{0.,.1,10.}) {
        auto scene=fixture(300.);auto& c=scene.cells[0].conversion;
        c.initial_precursor_fraction=.1;c.initial_charged_fraction=.8;c.precursor_yield=.42;
        c.degradation_rate_per_s=raw;c.reaction_rate_per_s=b;c.degradation_access_time_s=tau;
        const double r=raw/(1.+tau*raw);
        c.degradation_activation_j_per_mol=c.reaction_activation_j_per_mol=0.;
        c.net_heat_j_per_kg=c.gas_yield=c.gas_chemical_fraction=0.;
        Simulation sim(scene);sim.run_to_end();balance(sim.process_diagnostics());
        const auto& v=sim.thermal_states()[0];const double t=scene.settings.duration_s;
        const double healthy=.9*c.mass_kg*std::exp(-r*t);
        const double accessible=.1*c.mass_kg*std::exp(-b*t)+.42*r*.9*c.mass_kg*decay_feed(r,b,t);
        require(std::abs(healthy_mass(v)-healthy)<1e-14 &&
                std::abs(available_precursor_mass(v)-accessible)<1e-14,
                "CUDA gated chain differs from analytic solution");
        require(std::abs(v.temperature_k-300.)<1e-9,"Neutral gated chain generated heat");
    }
}
void exact_neutral_r1() {
    auto p=fixture().cells[0].conversion;GasModel g;g.reference_temperature_k=300.;
    p.reaction_rate_per_s=0.;ThermalState state;state.temperature_k=300.;state.reactant_kg=p.mass_kg;
    const double chemical=conversion_chemical(p,state),mass=state.reactant_kg;
    const double heat=advance_conversion(p,g,state,1.,100.,1.,0.);refresh_conversion(p,state,1.,1.);
    require(heat==0 && state.released_energy_j==0 && state.generated_gas_kg==0,"R1 creates heat or gas");
    require(std::abs(state.reactant_kg-mass*std::exp(-2.))<1e-16,"R1 is not continuous Arrhenius aging");
    require(std::abs(state.reactant_kg+state.activated_kg-mass)<1e-16,"R1 loses precursor mass");
    require(std::abs(conversion_chemical(p,state)-chemical)<1e-12,"R1 loses stored chemical potential");
    require(state.runaway_started_s<0 && state.mode==CellMode::Healthy,"Slow aging is reported as runaway");
    auto split=ThermalState{};split.temperature_k=300.;split.reactant_kg=mass;
    for(int j=0;j<100;++j)advance_conversion(p,g,split,1.,1.,1.,j);
    require(std::abs(split.activated_kg-state.activated_kg)<1e-16,"R1 depends on step partition");
    require(completion_rate(fixture().cells[0].conversion,500.)/
        completion_rate(fixture().cells[0].conversion,300.)>1e8,"R2 does not accelerate strongly with temperature");
}
void gas_yield_and_mesh() {
    const auto p=fixture().cells[0].conversion;ThermalState s;s.temperature_k=500.;s.reactant_kg=p.mass_kg;
    require(std::abs(effective_gas_yield(p,s,1.)-.2)<1e-15,"Gas yield reference");
    s.temperature_k=700.;const double hot=effective_gas_yield(p,s,1.);
    require(hot>.2 && hot<=p.gas_yield_max,"Gas yield temperature response");
    s.reactant_kg*=.5;require(effective_gas_yield(p,s,1.)<hot,"Gas yield ignores density");
    const double coarse=effective_gas_yield(p,s,1.);s.reactant_kg/=27.;
    require(std::abs(effective_gas_yield(p,s,1./27.)-coarse)<1e-15,"Gas yield depends on voxel mass");
    s.temperature_k=1e6;require(effective_gas_yield(p,s,1./27.)==p.gas_yield_max,"Gas yield exceeds physical bounds");
    auto scene=fixture(300.);auto& law=scene.cells[0].conversion;
    law.net_heat_j_per_kg=law.gas_yield=law.gas_chemical_fraction=0.;law.initial_precursor_fraction=.2;
    const double ka=degradation_rate(law,300.),kb=completion_rate(law,300.);
    const double virgin=law.mass_kg*.8*std::exp(-ka*scene.settings.duration_s);
    const double precursor=law.mass_kg*.2*std::exp(-kb*scene.settings.duration_s)+
        law.mass_kg*.8*ka/(kb-ka)*(std::exp(-ka*scene.settings.duration_s)-std::exp(-kb*scene.settings.duration_s));
    for(int n:{1,3}) {
        scene.cells[0].thermal_divisions={n,n,n};Simulation sim(scene);sim.run_to_end();balance(sim.process_diagnostics());
        double a=0.,b=0.;for(const auto& node:sim.thermal_states()){a+=node.reactant_kg;b+=node.activated_kg;}
        require(std::abs(a-virgin)<1e-14 && std::abs(b-precursor)<1e-14,"CUDA R1/R2 differs from analytic chain");
        require(std::abs(sim.cells()[0].temperature_k-300.)<1e-10,"Neutral chain creates heat");
    }
}
void rupture_and_oxygen(bool diagnose_step=false) {
    auto progress=[](const char* phase,const Simulation& sim){
        std::cout << "rupture_and_oxygen: " << phase << " t=" << sim.time_s()
                  << " steps=" << sim.step_count() << '\n';
    };
    auto scene=fixture();ShellConfig sh;sh.contents_id="B";sh.material_id="test-polymer";
    sh.thickness_m=.001;sh.density_kg_m3=1200.;sh.specific_heat_j_kg_k=1000.;
    sh.conductivity_w_per_m_k={.2,.2,.2};sh.contents_contact_h=2.;sh.seam_contact_h=5.;add_physical_shell(scene,sh);
    GasCompartment outer;outer.id="air";outer.volume_m3=.001;outer.initial_temperature_k=300.;
    outer.initial_mass_kg=101325*.001/(287*300.);outer.initial_oxidizer_mass_fraction=.232;outer.reaction_rate_per_s=5.;
    scene.gas_compartments.push_back(outer);
    GasChannel ch;ch.id="rupture";ch.from=0;ch.to=1;ch.shell_object=6;ch.port_id="B:case:+z:outer";
    ch.opening_pressure_pa=1e12;ch.rupture=true;ch.shell_thermal_volume=0;
    ch.opening.enabled=ch.opening.whole_plate=ch.opening.stochastic_front=true;
    ch.opening.area_rate_per_s=10000.;ch.opening.front_fragment_fraction=1.;
    ch.discharge_coefficient*=1e-7/gas_channel_area(scene,ch);scene.gas_channels={ch};
    if(diagnose_step) {
        scene.gas_channels[0].opening_pressure_pa=10000.;scene.settings.duration_s=.5;
        // Sample away from output boundaries: an aligned final step is shorter
        // than the physical accuracy bound and cannot identify that bound.
        Simulation diagnostic(scene);double next_report=.100037;
        while(!diagnostic.finished()) {
            diagnostic.step();balance(diagnostic.process_diagnostics());
            if(diagnostic.time_s()<next_report && !diagnostic.finished())continue;
            const auto state=diagnostic.thermal_states()[0];
            const auto gases=diagnostic.process_diagnostics().gas;
            const auto& c=scene.cells[0].conversion;
            const double source=(completion_rate(c,state.temperature_k)*available_precursor_mass(state)+
                precursor_branch(c,state.temperature_k)*degradation_rate(c,state.temperature_k)*healthy_mass(state))*
                maximum_gas_yield(c)*scene.gas_model.cv_j_per_kg_k*std::abs(state.temperature_k-gases[0].temperature_k);
            const double injection_limit=source>0. ? scene.gas_model.max_temperature_step_k*gases[0].mass_kg*
                scene.gas_model.cv_j_per_kg_k/source : 1e300;
            const double combustion_power=5.*std::min(gases[1].chemical_j,gases[1].oxidizer_kg*13.1e6);
            const double combustion_limit=combustion_power>0. ? scene.gas_model.max_temperature_step_k*gases[1].mass_kg*
                scene.gas_model.cv_j_per_kg_k/combustion_power : 1e300;
            std::cout << "step diagnostic: t=" << diagnostic.time_s() << " actual_dt=" << diagnostic.last_dt_s()
                      << " gas_source_temperature_bound=" << injection_limit
                      << " gas_combustion_temperature_bound=" << combustion_limit << '\n';
            next_report+=.1;
        }
        return;
    }
    Simulation sealed(scene);progress("sealed begin",sealed);
    auto last_report=std::chrono::steady_clock::now();
    while(sealed.advance()) {
        if(std::chrono::steady_clock::now()-last_report>std::chrono::seconds(10)) {
            progress("sealed",sealed);last_report=std::chrono::steady_clock::now();
        }
    }
    progress("sealed complete",sealed);auto d=sealed.process_diagnostics();balance(d);
    require(sealed.cells()[0].released_energy_j>0 && d.gas[0].mass_kg>scene.gas_compartments[0].initial_mass_kg,"Sealed R2 produces no heat/gas");
    require(d.gas[0].chemical_j>0 && d.gas[0].released_energy_j==0,"R3 burned inside oxygen-free cell");
    require(d.gas[1].released_energy_j==0 && !d.channels[0].open,"External flame crossed intact casing");
    scene.gas_channels[0].opening_pressure_pa=10000.;double temperature[2]{};
    for(int level=0;level<2;++level) {
        auto refined=scene;const double scale=level?.5:1.;refined.settings.max_dt_s*=scale;
        refined.cells[0].conversion.max_fraction_per_step*=scale;refined.cells[0].conversion.max_temperature_step_k*=scale;
        refined.gas_model.max_fraction_per_step*=scale;refined.gas_model.max_temperature_step_k*=scale;
        Simulation opened(refined);std::cout << "rupture refinement level=" << level << '\n';
        progress("opened begin",opened);last_report=std::chrono::steady_clock::now();
        while(!opened.finished()) {
            opened.step();balance(opened.process_diagnostics());
            if(std::chrono::steady_clock::now()-last_report>std::chrono::seconds(10)) {
                progress("opened",opened);last_report=std::chrono::steady_clock::now();
            }
        }
        progress("opened complete",opened);
        d=opened.process_diagnostics();require(d.channels[0].transferred_kg>0 && d.gas[1].released_energy_j>0,"Released gas cannot burn outside");
        require(d.gas[0].released_energy_j==0,"Internal R3 found nonexistent oxygen");
        temperature[level]=opened.cells()[0].temperature_k;
    }
    require(std::abs(temperature[1]-temperature[0])<.5,"R123 coupled trajectory fails refinement");
    std::cout<<"R123 rupture refinement: "<<std::abs(temperature[1]-temperature[0])<<" K\n";
}
void initial_capacity_and_tiles() {
    auto scene=fixture();scene.cells[0].thermal_divisions={3,3,3};scene.cells[0].conversion.activated_cp=1500.;
    auto mesh=build_thermal_mesh(scene);std::vector<ThermalState> reference;
    for(int tile:{64,128,256}) {
        CudaSolver solver(scene,mesh,tile);balance(solver.process_diagnostics());
        RuntimeParameters runtime;for(int j=0;j<20;++j)solver.step(j*.0001,.0001,.4,runtime);
        balance(solver.process_diagnostics());std::vector<ThermalState> state;solver.download_field(state);
        if(reference.empty())reference=state;
        else for(std::size_t j=0;j<state.size();++j)require(state[j].stored_energy_j==reference[j].stored_energy_j &&
            state[j].activated_kg==reference[j].activated_kg && state[j].reactant_kg==reference[j].reactant_kg,"R123 depends on CUDA tile");
    }
}
void r1_byproduct_branch() {
    ConversionLaw p=fixture().cells[0].conversion;GasModel g;g.reference_temperature_k=300.;
    p.reaction_rate_per_s=0.;p.precursor_yield=.25;p.precursor_yield_temperature_per_k=0.;
    ThermalState s;s.temperature_k=300.;s.reactant_kg=p.mass_kg;
    const double q0=conversion_chemical(p,s);
    const double heat=advance_conversion(p,g,s,1.,10.,1.,0.);
    const double da=p.mass_kg-s.reactant_kg;
    require(heat==0 && s.generated_gas_kg==0 && s.released_energy_j==0,"Branched R1 creates heat or gas");
    require(std::abs(s.activated_kg-.25*da)<1e-16,"R1 byproduct is not the precursor fraction");
    require(std::abs(s.residue_kg-.75*da)<1e-16,"Complement of R1 is not inert residue");
    require(std::abs(s.sterilized_chemical_j-p.net_heat_j_per_kg*.75*da)<1e-12,"Inert path is not a chemical sink");
    require(std::abs(conversion_chemical(p,s)+s.sterilized_chemical_j-q0)<1e-12,"Branching leaks chemical reserve");
    require(std::abs(precursor_branch(p,300.)-.25)<1e-15,"Reference branch");
    p.precursor_yield_temperature_per_k=.02;
    require(std::abs(precursor_branch(p,p.precursor_temperature_ref_k+std::log(2.)/.02)-.5)<1e-12,"Heat does not raise R1→B yield");
    p.precursor_yield_temperature_per_k=0.;
    p.precursor_yield=2.;require(precursor_branch(p,300.)==1.,"Branch exceeds 1");
}
void tensor_without_length() {
    ConnectivityLaw law;law.kind=TransitionKind::DirectedGeometry;
    law.background_conductance_w_per_k=1.;law.active_conductance_w_per_k=9.;
    law.destroyed_background_conductance_w_per_k=.1;law.destroyed_active_conductance_w_per_k=2.;
    law.destroyed_geometry_reference_logit=-2.;law.endpoint_a.linear={1.,0.,0.};law.endpoint_b.linear={-1.,0.,0.};
    auto a=evaluate_directed_geometry(law,{},0,500.,300.,0.,0.,0.,1.,0.,1.,1);
    auto b=evaluate_directed_geometry(law,{},0,500.,300.,0.,0.,0.,1.,0.,1.,-1);
    require(a.conductance_w_per_k!=b.conductance_w_per_k,"Tensor contact symmetrizes directions");
    law.l0_m=100.;law.destroyed_l_m=1e9;law.activation_width_m=0.;
    auto unchanged=evaluate_directed_geometry(law,{},0,500.,300.,0.,0.,0.,1.,0.,1.,1);
    require(a.conductance_w_per_k==unchanged.conductance_w_per_k && unchanged.l_m==0.,"Tensor contact uses an independent length");
}
void volatile_full_solver() {
    auto s=fixture(600.);s.settings.duration_s=.05;s.settings.max_dt_s=.001;
    auto& c=s.cells[0].conversion;c.initial_precursor_fraction=0.;
    c.degradation_activation_j_per_mol=0.;c.degradation_rate_per_s=1e-9;
    c.volatile_phase.initial_mass_kg=.001;c.volatile_phase.chemical_j_per_kg=2e6;
    s.gas_model.vapor_fuel_heat_j_kg=2e6;s.gas_model.mixing_diffusivity_m2_s=.001;
    s.gas_compartments[0].thermal_cell=0;s.gas_compartments[0].reactant_density_kg_m3=2000.;
    s.gas_compartments[0].residue_density_kg_m3=2000.;
    const auto mesh=build_thermal_mesh(s);RuntimeParameters runtime;
    CudaSolver control(s,mesh,64),retry(s,mesh,256);
    auto old_volume=control.save_state();
    const auto version=old_volume.find("cuda-state-v6");
    require(version!=std::string::npos,"Missing occupied-volume checkpoint version");
    old_volume.replace(version,13,"cuda-state-v5");
    old_volume.resize(old_volume.size()-sizeof(std::uint64_t));
    const auto hash=checkpoint::checksum(old_volume.data(),old_volume.size());
    old_volume.append(reinterpret_cast<const char*>(&hash),sizeof(hash));
    bool rejected=false;
    try { retry.restore_state(old_volume); }
    catch(const std::runtime_error& e) { rejected=std::string(e.what()).find("occupied-volume")!=std::string::npos; }
    require(rejected,"Old pore pressure history silently accepted");
    const auto initial=retry.process_diagnostics();balance(initial);
    std::vector<ThermalState> before,after;retry.download_field(before);
    const double dt=retry.prepare_step(0.,.001,.4,runtime);
    retry.download_field(after);require(before[0].liquid_kg==after[0].liquid_kg,"Phase prepare publishes inventory");
    retry.discard_step();require(retry.prepare_step(0.,.001,.4,runtime)==dt,"Phase retry changes dt");retry.commit_step();
    control.step(0.,.001,.4,runtime);std::vector<ThermalState> ref;control.download_field(ref);retry.download_field(after);
    require(ref[0].liquid_kg==after[0].liquid_kg && ref[0].temperature_k==after[0].temperature_k,"Phase retry/tile changes trajectory");
    require(after[0].liquid_kg<.001,"CUDA solver did not run phase operator");balance(retry.process_diagnostics());
    Simulation sim(s);while(!sim.finished()){sim.step();balance(sim.process_diagnostics());}
    const auto d=sim.process_diagnostics();require(d.gas[0].vapor_kg>0 && d.gas[0].latent_j>0 && d.gas[0].chemical_j>0,"Phase payload missing from full solver");
    std::cout<<"volatile full CUDA solver: latent/mass/chemical closure and exact transactional retry pass\n";
}
void independent_short_cuda() {
    for(bool shared:{false,true}) for(bool decoupled:{false,true}) for(bool aging:{false,true}) for(int n:{1,3}) {
        if(shared && !decoupled)continue;
        auto scene=fixture(300.);auto& p=scene.cells[0].conversion;
        if(decoupled) {p.full_charge_energy_j=1234.;p.activated_cp=1400.;}
        scene.cells[0].thermal_divisions={n,n,n};
        p.initial_precursor_fraction=aging?0.:.4;p.initial_charged_fraction=aging?1.:.6;
        p.degradation_rate_per_s=aging?.2:0.;p.degradation_activation_j_per_mol=0.;
        if(decoupled && !aging)p.net_heat_j_per_kg=0.; // Charge heats even with zero intrinsic chemistry.
        p.reaction_rate_per_s=aging?.01:0.;p.reaction_activation_j_per_mol=0.;
        p.gas_yield=0.;p.gas_chemical_fraction=0.;
        p.internal_short_enabled=true;p.internal_short_onset=.1;p.internal_short_full=.3;p.internal_short_time_s=.2;
        p.internal_short_shared_cell=shared;
        Simulation sim(scene);sim.set_thermal_monte_carlo(true);
        const double initial_capacity=sim.cells()[0].heat_capacity_j_per_k;
        while(sim.time_s()<.5)sim.step(.5-sim.time_s());
        auto midpoint=sim.save_checkpoint("isc-test");
        Simulation continued(scene);continued.restore_checkpoint(midpoint,"isc-test");
        sim.run_to_end();balance(sim.process_diagnostics());
        continued.run_to_end();balance(continued.process_diagnostics());
        require(continued.thermal_states()[0].precursor_charge_energy_j==sim.thermal_states()[0].precursor_charge_energy_j,
                "ISC continuation changed charge trajectory");
        require(continued.thermal_states()[0].temperature_k==sim.thermal_states()[0].temperature_k,
                "ISC continuation changed thermal trajectory");
        double reserve=0.,short_heat=0.;const auto& mesh=sim.thermal_mesh();const auto& states=sim.thermal_states();
        for(std::size_t i=0;i<states.size();++i){reserve+=states[i].precursor_charge_energy_j;
            short_heat+=internal_short_released(p,states[i],mesh.volumes[i].capacity_j_per_k/scene.cells[0].heat_capacity_j_per_k);}
        const double initial=p.mass_kg*p.initial_charged_fraction*charge_energy_per_kg(p);
        const double expected=initial*std::exp(-internal_short_exposure(p,p.initial_precursor_fraction,
            1.-p.initial_precursor_fraction,p.degradation_rate_per_s,scene.settings.duration_s));
        require(std::abs(reserve-expected)<1e-7,"CUDA ISC differs from analytic charge decay");
        require(std::abs(short_heat+reserve-initial)<1e-8,"CUDA ISC energy diagnostic");
        require(short_heat>1. && sim.cells()[0].temperature_k>300.,"CUDA ISC did not heat contents");
        if(!aging)require(states[0].r2_reacted_kg==0.,"ISC consumed R2 reagent");
        if(decoupled && !aging)require(std::abs(sim.cells()[0].heat_capacity_j_per_k-initial_capacity)<1e-9,
                                       "CUDA ISC changed heat capacity without chemistry or mass loss");
        auto bytes=sim.save_checkpoint("isc-test");Simulation restored(scene);
        restored.restore_checkpoint(bytes,"isc-test");balance(restored.process_diagnostics());
        require(restored.thermal_states()[0].precursor_charge_energy_j==states[0].precursor_charge_energy_j,"ISC restart loses charge");
        CudaSolver original(scene,build_thermal_mesh(scene));auto raw=original.save_state();
        if(shared) {
            const auto mesh2=build_thermal_mesh(scene);CudaSolver retried(scene,mesh2),control(scene,mesh2);
            RuntimeParameters runtime;
            retried.prepare_step(0.,.001,.4,runtime);retried.discard_step();
            retried.step(0.,.001,.4,runtime);control.step(0.,.001,.4,runtime);
            std::vector<ThermalState> a,b;retried.download_field(a);control.download_field(b);
            for(std::size_t k=0;k<a.size();++k)
                require(a[k].precursor_charge_energy_j==b[k].precursor_charge_energy_j &&
                        a[k].stored_energy_j==b[k].stored_energy_j,"Discarded shared short leaked into committed state");
        }
        if(decoupled) {
            auto other=scene;other.cells[0].conversion.full_charge_energy_j+=1.;
            CudaSolver changed_energy(other,build_thermal_mesh(other));bool bad=false;
            try{changed_energy.restore_state(raw);}catch(const std::runtime_error&){bad=true;}
            require(bad,"Changed electrical reserve accepted checkpoint");
            other.cells[0].conversion.full_charge_energy_j=-1.;
            other.cells[0].conversion.internal_short_shared_cell=false;
            CudaSolver old_capacity(other,build_thermal_mesh(other));bad=false;
            try{old_capacity.restore_state(raw);}catch(const std::runtime_error&){bad=true;}
            require(bad,"Old SOC-dependent capacity accepted new checkpoint");
        }
        scene.cells[0].conversion.internal_short_time_s*=2.;
        CudaSolver changed(scene,build_thermal_mesh(scene));bool rejected=false;
        try{changed.restore_state(raw);}catch(const std::runtime_error&){rejected=true;}
        require(rejected,"Changed ISC law accepted old checkpoint");
        scene.cells[0].conversion.internal_short_enabled=false;
        scene.cells[0].conversion.internal_short_shared_cell=false;
        CudaSolver legacy(scene,build_thermal_mesh(scene));rejected=false;
        try{legacy.restore_state(raw);}catch(const std::runtime_error&){rejected=true;}
        require(rejected,"Legacy chemistry accepted ISC checkpoint");
    }
    std::cout<<"Internal short CUDA: analytic charge decay, mesh refinement, ledgers and restart pass\n";
}
void localized_shared_short_cuda() {
    double first_result=-1.;
    for(int n:{4,8}) {
        auto scene=fixture(300.);auto& cell=scene.cells[0];auto& p=cell.conversion;
        scene.settings.duration_s=.4;scene.settings.max_dt_s=.001;
        cell.thermal_divisions={n,1,1};cell.conductivity_w_per_m_k={1e-20,1e-20,1e-20};
        cell.initial_temperature_field_k.assign(n,300.);
        for(int i=0;i<n/4;++i)cell.initial_temperature_field_k[i]=600.;
        p.full_charge_energy_j=1.;p.initial_precursor_fraction=0.;p.initial_charged_fraction=1.;
        p.net_heat_j_per_kg=0.;p.reaction_rate_per_s=0.;p.gas_yield=0.;p.gas_chemical_fraction=0.;
        p.degradation_reference_k=600.;p.degradation_rate_per_s=100.;p.degradation_activation_j_per_mol=200000.;
        p.internal_short_enabled=true;p.internal_short_shared_cell=true;
        p.internal_short_onset=.1;p.internal_short_full=.3;p.internal_short_time_s=.2;
        Simulation sim(scene);sim.run_to_end();balance(sim.process_diagnostics());
        double reserve=0.,hot_heat=0.,cold_heat=0.,cold_charge=0.;
        for(int i=0;i<n;++i) {
            const auto& s=sim.thermal_states()[i];reserve+=s.precursor_charge_energy_j;
            if(i<n/4)hot_heat+=s.released_energy_j;
            else {cold_heat+=s.released_energy_j;cold_charge+=s.precursor_charge_energy_j;}
        }
        const double x=.25*internal_short_exposure(p,0.,1.,100.,.4);
        require(std::abs(reserve-std::exp(-x))<2e-5,"Localized shared ISC differs from frozen-path analytic decay");
        require(cold_charge<.75-.1,"Intact volumes did not supply charge to remote short");
        require(cold_heat<1e-8 && hot_heat>.1,"Shared ISC heat was smeared into intact volumes");
        require(std::abs(reserve+hot_heat+cold_heat-1.)<1e-10,"Shared ISC debit/heat mismatch");
        if(first_result>=0.)require(std::abs(reserve-first_result)<1e-10,"Shared ISC depends on thermal subdivision");
        first_result=reserve;
    }
    std::cout<<"Shared-cell ISC: localized heating, remote charge draw and spatial refinement pass\n";
}
void shared_short_charging_cuda() {
    double previous=-1.;
    for(bool shared:{false,true}) {
        auto scene=fixture(300.);scene.settings.duration_s=.2;
        auto& cell=scene.cells[0];auto& p=cell.conversion;
        cell.thermal_divisions={2,2,2};
        p.initial_precursor_fraction=.4;p.initial_charged_fraction=.2;
        p.full_charge_energy_j=100.;p.net_heat_j_per_kg=0.;
        p.degradation_rate_per_s=0.;p.reaction_rate_per_s=0.;p.gas_yield=0.;p.gas_chemical_fraction=0.;
        p.charge_conversion_per_nominal_charge=1.;
        p.internal_short_enabled=true;p.internal_short_shared_cell=shared;
        p.internal_short_onset=.1;p.internal_short_full=.3;p.internal_short_time_s=.2;
        auto& e=cell.electrical;e.enabled=true;e.current_a=1.;e.resistance_ohm=.01;
        e.charge_acceptance_fraction=1.;e.nominal_capacity_coulomb=1.;
        cell.voltage_profile_v={{{0.,200.}},{{1.,200.}}};
        Simulation sim(scene);sim.run_to_end();const auto d=sim.process_diagnostics();balance(d);
        double reserve=0.,heat=0.;
        for(const auto& v:sim.thermal_states()){reserve+=v.precursor_charge_energy_j;heat+=v.released_energy_j;}
        require(d.electrical_chemical_input_j>1.,"Shared ISC test did not receive paid charging");
        require(d.electrical_chemical_input_j+sim.joule_energy_j()<=40.+1e-8,"ISC charging exceeded supplied work");
        require(std::abs(reserve+heat-20.-d.electrical_chemical_input_j)<1e-8,"Concurrent charging/short energy closure");
        if(previous>=0.)require(std::abs(reserve-previous)<1e-8,"Uniform common/local ISC with charging differ");
        previous=reserve;
    }
    std::cout<<"Shared-cell ISC: concurrent paid charging, local-limit equivalence and balances pass\n";
}
#include "degradation_short_checks.hpp"
int main(int argc,char** argv){try {
    std::cout << std::unitbuf;
    if(argc==2 && std::string(argv[1])=="--step-selection-diagnostic") {
        rupture_and_oxygen(true);return 0;
    }
    auto check=[](const char* name,auto test){std::cout << "reaction_chain: " << name << '\n';test();};
    std::cout << "reaction_chain: degradation-limited stochastic short\n";
    degradation_short_cuda();
    if(argc==2 && std::string(argv[1])=="--degradation-short-only")return 0;
    check("shared short charging",shared_short_charging_cuda);
    check("localized shared short",localized_shared_short_cuda);
    check("independent short",independent_short_cuda);
    if(argc==2 && std::string(argv[1])=="--short-only")return 0;
    check("initial charge",initially_charged_is_not_aged);
    check("R1 gate",charged_r1_gate_cuda);
    check("neutral R1",exact_neutral_r1);
    check("gas yield and mesh",gas_yield_and_mesh);
    check("stochastic rupture and oxygen",[]{rupture_and_oxygen();});
    check("initial capacity and tiles",initial_capacity_and_tiles);
    check("R1 byproduct",r1_byproduct_branch);
    check("tensor geometry",tensor_without_length);
    check("volatile full solver",volatile_full_solver);
    std::cout<<"R1/R2/R3: analytic chain, balances, oxygen/casing, density, refinement and CUDA tiles pass\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
