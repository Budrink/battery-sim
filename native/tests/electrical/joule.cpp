#include "battery_native/simulation/simulation.hpp"
#include "battery_native/electrical/joule.hpp"
#include "battery_native/chemistry/conversion.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace battery;
void require(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}
Scenario fixture() {
    Scenario s;s.settings={.duration_s=2.,.max_dt_s=.2,.output_interval_s=.5,.stability_factor=.4};CellConfig c;c.id="battery";c.dimensions_m={.02,.02,.02};
    c.thermal_divisions={3,3,3};c.heat_capacity_j_per_k=10.;c.initial_temperature_k=300.;
    c.electrical.enabled=true;c.electrical.current_a=35.;c.electrical.resistance_ohm=.02;
    s.cells={c};return s;
}
void passive_resistive_heater() {
    auto s=fixture();s.cells[0].is_battery=false;s.cells[0].id="heater";
    Simulation sim(s);sim.run_to_end();
    require(sim.battery_count()==0 && sim.events().empty(),"Resistive heater is reported as a battery failure");
    require(std::abs(sim.joule_energy_j()-49.)<1e-10 &&
        std::abs(sim.cells()[0].temperature_k-304.9)<1e-10,"Passive heater I2R balance");
    require(std::abs(sim.energy_balance_residual_j())<1e-8,"Passive heater heat is missing from ledger");
    s.cells[0].electrical.charge_acceptance_fraction=.5;
    bool rejected=false;try {build_thermal_mesh(s);}catch(const std::runtime_error&){rejected=true;}
    require(rejected,"Passive heater accepts battery charge chemistry");
}
void analytic_and_mesh() {
    for(int n:{1,3,4})for(bool uniform:{false,true})for(double sign:{-1.,1.}) {
        auto scene=fixture();scene.cells[0].thermal_divisions={n,n,n};scene.cells[0].isothermal=uniform;
        scene.cells[0].electrical.current_a*=sign;Simulation sim(scene);sim.run_to_end();
        const double heat=35.*35.*.02*2.;
        require(std::abs(sim.joule_energy_j()-heat)<1e-10,"Whole-cell Joule heat multiplied by voxel count");
        require(std::abs(sim.cells()[0].temperature_k-(300.+heat/10.))<1e-10,"I^2 R temperature differs from analytic solution");
        require(sim.released_energy_j()==0 && std::abs(sim.chemical_balance_residual_j())<1e-12,"Joule heat is charged to chemical fuel");
        require(std::abs(sim.energy_balance_residual_j())<1e-8,"Joule heat missing from global thermal balance");
    }
}
void profile_and_resistance() {
    ElectricalLaw p;CurrentPoint points[]{{0.,-2.},{1.,2.},{2.,0.}};CurrentView drive{points,3};
    require(std::abs(squared_current_integral(p,drive,0.,2.)-8./3.)<1e-14,"Piecewise linear I^2 integral");
    require(std::abs(squared_current_integral(p,drive,.3,1.4)-
        squared_current_integral(p,drive,.3,.2)-squared_current_integral(p,drive,.5,1.2))<1e-14,"Current knots change energy with time partition");
    auto scene=fixture();scene.cells[0].electrical.current_a=0.;
    scene.cells[0].current_profile_a={{{0.,-2.}},{{1.,2.}},{{2.,0.}}};
    scene.settings.max_dt_s=2.;Simulation one(scene);one.run_to_end();
    scene.settings.max_dt_s=.037;Simulation split(scene);split.run_to_end();
    require(std::abs(one.joule_energy_j()-.02*8./3.)<1e-14 && std::abs(split.joule_energy_j()-one.joule_energy_j())<1e-14,"CUDA integration of ramped/reversed current");
    p.temperature_log_slope_per_k=-.01;
    require(electrical_resistance(p,400.)<electrical_resistance(p,300.),"Temperature resistance law ignored");
    require(electrical_resistance(p,1e6)==p.min_resistance_ohm,"Resistance lower bound");
    p.temperature_log_slope_per_k=1000.;require(electrical_resistance(p,400.)==p.max_resistance_ohm,"Resistance upper bound");
    ConversionLaw chemistry;chemistry.enabled=true;p.product_conductivity_ratio=.2;
    require(electrical_mixture_factor(p,chemistry,0.,0.,1.,1.)==.2,"Condensed residue became an electrical insulator");
    require(electrical_mixture_factor(p,chemistry,.5,0.,.5,1.)==.6,"Electrical mixture law ignored material inventory");
}
void mixed_energy_and_tiles() {
    auto scene=fixture();scene.gas_model.reference_temperature_k=300.;scene.gas_model.split_transport=true;scene.gas_model.cuda_network_transport=true;
    auto& p=scene.cells[0].conversion;p.enabled=true;p.mass_kg=.004;p.net_heat_j_per_kg=200000.;
    p.degradation_rate_per_s=.02;p.degradation_reference_k=300.;p.degradation_activation_j_per_mol=20000.;
    p.reaction_rate_per_s=.1;p.reaction_reference_k=300.;p.reaction_activation_j_per_mol=100000.;
    p.initial_precursor_fraction=.1;p.gas_compartment=0;
    GasCompartment g;g.id="internal";g.owner_cell=0;g.volume_m3=1e-6;g.initial_temperature_k=300.;g.initial_mass_kg=1e-6;
    scene.gas_compartments={g};scene.settings.duration_s=.1;Simulation mixed(scene);mixed.run_to_end();
    const auto d=mixed.process_diagnostics();
    require(mixed.released_energy_j()>0 && mixed.joule_energy_j()>0,"Chemical and Joule sources not both active");
    require(std::abs(d.chemical_residual_j)<1e-9 && std::abs(d.thermal_residual_j)<1e-8,"Mixed source ledger");
    const auto mesh=build_thermal_mesh(scene);std::vector<ThermalState> baseline;
    for(int tile:{64,128,256}) {
        CudaSolver solver(scene,mesh,tile);RuntimeParameters runtime;for(int i=0;i<10;++i)solver.step(i*.0001,.0001,.4,runtime);
        std::vector<ThermalState> state;solver.download_field(state);
        if(baseline.empty())baseline=state;
        else for(std::size_t i=0;i<state.size();++i)require(state[i].stored_energy_j==baseline[i].stored_energy_j &&
            state[i].joule_energy_j==baseline[i].joule_energy_j,"Joule source depends on CUDA block");
    }
}
void kirchhoff_axes_and_paths() {
    for(int axis=0;axis<3;++axis) {
        auto scene=fixture();auto& c=scene.cells[0];c.dimensions_m={.011,.087,.187};
        c.thermal_divisions={2,3,4};c.electrical.terminal_axis=axis;
        Simulation sim(scene);sim.step(1e-5);const auto e=sim.electrical_states()[0];
        require(e.error==0 && std::abs(e.resistance_ohm-.02)<1e-12,"Reference whole-cell R depends on mesh/axis/aspect ratio");
        require(std::abs(e.current_a-e.outlet_current_a)<1e-9,"Kirchhoff loses terminal current");
        require(e.kcl_relative_residual<1e-10 && e.power_relative_residual<1e-10,"Electrical KCL/power residual");
    }
    for(bool parallel:{false,true}) {
        auto scene=fixture();auto& c=scene.cells[0];
        c.thermal_divisions=parallel?std::array<int,3>{1,2,1}:std::array<int,3>{2,1,1};
        c.initial_temperature_field_k={300.,310.};c.heat_capacity_j_per_k=1000.;
        c.electrical.terminal_axis=0;c.electrical.reference_temperature_k=300.;
        c.electrical.temperature_log_slope_per_k=std::log(4.)/10.;
        Simulation sim(scene);sim.step(1e-5);const auto e=sim.electrical_states()[0];const auto& nodes=sim.thermal_states();
        const double expected=.02*(parallel?1.6:2.5);
        require(std::abs(e.resistance_ohm-expected)<1e-12,"Kirchhoff differs from analytic series/parallel equivalent");
        const double ratio=nodes[1].joule_energy_j/nodes[0].joule_energy_j;
        require(std::abs(ratio-(parallel?.25:4.))<1e-10,"Series/parallel local Joule heat does not follow redistributed currents");
        require(std::abs(sim.joule_energy_j()-35.*35.*expected*sim.time_s())<1e-12,"Sum local Joule heat != I*ohmic_drop*dt");
    }
    // Multiple voxels per thread, nonuniform coefficients and a nontrivial CG
    // solution: eight layers in series, each containing 64 parallel paths.
    auto scene=fixture();auto& c=scene.cells[0];c.thermal_divisions={8,8,8};c.heat_capacity_j_per_k=1000.;
    c.electrical.reference_temperature_k=300.;c.electrical.temperature_log_slope_per_k=std::log(4.)/10.;
    double expected=0.;
    for(int z=0;z<8;++z) {
        const double temperature=300.+10.*z/7.;expected+=.02*std::pow(4.,z/7.)/8.;
        for(int i=0;i<64;++i)c.initial_temperature_field_k.push_back(temperature);
    }
    Simulation large(scene);large.step(1e-5);const auto e=large.electrical_states()[0];
    require(std::abs(e.resistance_ohm-expected)<1e-10 && e.iterations>0,"512-node Kirchhoff solve differs from layered series solution");
}
void finite_product_conductivity() {
    auto scene=fixture();scene.settings.duration_s=.1;scene.settings.max_dt_s=.01;
    auto& c=scene.cells[0];c.electrical.current_a=.01;c.electrical.product_conductivity_ratio=.2;c.heat_capacity_j_per_k=1000.;
    auto& law=c.conversion;law.enabled=true;law.mass_kg=.004;law.precursor_yield=0.;law.gas_compartment=0;
    law.degradation_rate_per_s=3.;law.degradation_reference_k=300.;law.degradation_activation_j_per_mol=20000.;
    law.reaction_activation_j_per_mol=100000.;law.net_heat_j_per_kg=200000.;
    GasCompartment gas;gas.id="pore";gas.owner_cell=0;gas.volume_m3=1e-6;gas.initial_mass_kg=1e-6;gas.initial_temperature_k=300.;
    scene.gas_compartments={gas};Simulation sim(scene);sim.run_to_end();const auto e=sim.electrical_states()[0];
    const double virgin=std::exp(-3.*e.time_s),mix=virgin+.2*(1.-virgin);
    require(std::abs(e.resistance_ohm-.02/mix)<1e-9,"R1 product mixture does not modify Kirchhoff resistance");
    require(e.resistance_ohm>.02 && sim.joule_energy_j()>0. && sim.released_energy_j()==0.,"Inert residue either isolates current or invents reaction heat");
    require(std::abs(sim.energy_balance_residual_j())<1e-7 && std::abs(sim.chemical_balance_residual_j())<1e-8,"R1 conductivity change breaks energy/chemical ledger");
    for(double bad:{0.,-1.,1.1}) {
        auto invalid=scene;invalid.cells[0].electrical.product_conductivity_ratio=bad;bool rejected=false;
        try{Simulation test(invalid);}catch(const std::runtime_error&){rejected=true;}
        require(rejected,"Invalid product conductivity silently accepted");
    }
}
void voltage_work_bound() {
    auto s=fixture();s.cells[0].electrical.reversible_voltage_floor_v=3.65;
    s.cells[0].voltage_profile_v={{{0.,4.4}},{{2.,4.4}}};
    Simulation valid(s);valid.step(.001);
    s.cells[0].voltage_profile_v={{{0.,4.2}},{{2.,4.2}}};
    bool rejected=false;try{Simulation invalid(s);invalid.step(.001);}catch(const std::runtime_error&){rejected=true;}
    require(rejected,"Kirchhoff heating exceeded measured electrical work minus declared reversible-energy prior");
    ElectricalLaw e;CurrentPoint i[]{{0.,0.},{10.,2.}},u[]{{0.,4.},{10.,6.}};
    const double work=electrical_work_integral(e,{i,2},{u,2},0.,10.);
    require(std::abs(work-160./3.)<1e-12,"I*U integral must use both linear drive profiles");
    require(std::abs(work-electrical_work_integral(e,{i,2},{u,2},0.,3.1)-electrical_work_integral(e,{i,2},{u,2},3.1,6.9))<1e-12,
        "Electrical work changes when a step is partitioned");
    // The direct solver API may request a cap larger than runtime.max_dt_s.
    // A still-dormant drive inside that interval must not suppress I²R.
    auto delayed=fixture();delayed.cells[0].electrical.current_a=0.;
    delayed.cells[0].current_profile_a={{{0.,0.}},{{1.,0.}},{{1.000001,2.}},{{2.,2.}}};
    const auto mesh=build_thermal_mesh(delayed);CudaSolver solver(delayed,mesh);RuntimeParameters runtime;
    const double dt=solver.step(0.,2.,.4,runtime);
    require(dt>1.1,"Dormant-drive fixture did not cross its switch-on time");
    std::vector<CellState> cells;std::vector<InterfaceState> links;solver.download_macros(cells,links);
    CurrentPoint knots[]{{0.,0.},{1.,0.},{1.000001,2.},{2.,2.}};
    const double expected=.02*squared_current_integral(delayed.cells[0].electrical,{knots,4},0.,dt);
    require(std::abs(cells[0].joule_energy_j-expected)<1e-12 && expected>0.,"Delayed current start skipped the Kirchhoff/Joule solve");
}
void completed_drive_profiles() {
    ElectricalLaw law;
    CurrentPoint current[]{{0.,2.},{2.,2.}};
    CurrentPoint voltage[]{{0.,4.},{1.,6.}};
    require(std::abs(electrical_work_integral(law,{current,2},{voltage,2},0.,2.)-22.)<1e-13,
        "Electrical work cannot cross the shorter voltage profile's last knot");
    require(std::abs(electrical_work_integral(law,{current,2},{voltage,2},1.1,.4)-4.8)<1e-13,
        "Completed voltage profile must hold its last value");
    CurrentPoint off[]{{0.,2.},{1.,0.}},single[]{{0.,4.}};
    require(electrical_work_integral(law,{off,2},{voltage,2},1.1,.4)==0.,
        "Source OFF/compliance tail has nonzero work");
    require(std::abs(electrical_work_integral(law,{current,2},{single,1},0.,2.)-16.)<1e-13,
        "Single-point voltage profile cannot be integrated");
    // Actual CUDA regression: the physical replay continues after measured
    // electrical current ends. Validation still evaluates the zero-work tail.
    auto scene=fixture();scene.settings.duration_s=2.;scene.settings.max_dt_s=.1;
    auto& cell=scene.cells[0];cell.electrical.reversible_voltage_floor_v=3.65;
    cell.current_profile_a={{{0.,35.}},{{.49,35.}},{{.5,0.}}};
    cell.voltage_profile_v={{{0.,4.5}},{{.5,60.}}};
    Simulation sim(scene);sim.run_to_end();
    CurrentPoint drive[]{{0.,35.},{.49,35.},{.5,0.}};
    const double expected=.02*squared_current_integral(cell.electrical,{drive,3},0.,2.);
    require(std::abs(sim.time_s()-2.)<1e-12 && std::abs(sim.joule_energy_j()-expected)<1e-10,
        "CUDA replay fails to continue through the source-OFF tail");
}
void heat_neutral_charging() {
    ConversionLaw c;c.mass_kg=.004;c.net_heat_j_per_kg=200000.;
    c.degradation_rate_per_s=1e-8;c.degradation_reference_k=300.;c.degradation_activation_j_per_mol=40000.;
    c.reaction_rate_per_s=0.;c.charge_conversion_per_nominal_charge=2.;
    ElectricalLaw e;e.enabled=true;e.charge_acceptance_fraction=1.;e.nominal_capacity_coulomb=35.*3600.;e.reference_temperature_k=300.;
    const double extra=charging_precursor_rate(c,e,35.);
    ThermalState s;s.temperature_k=300.;s.reactant_kg=c.mass_kg;GasModel g;
    const double q0=conversion_chemical(c,s);
    const double heat=advance_conversion(c,g,s,1.,10.,1.,0.,extra);
    require(heat==0. && s.generated_gas_kg==0. && s.released_energy_j==0.,"Charging creates a fourth heat source");
    require(std::abs(conversion_chemical(c,s)-q0-s.electrical_chemical_input_j)<1e-12,"Charging input not stored in chemical reserve");
    require(s.electrical_chemical_input_j>0. && s.precursor_from_charge_kg>0. && s.precursor_from_degradation_kg>0.,
        "The two formation sources are not accounted separately");
    require(std::abs(s.reactant_kg-c.mass_kg*std::exp(-(1e-8+extra)*10.))<1e-16,"Charging does not integrate physical time");
    c.degradation_activation_j_per_mol=180000.;
    require(charging_precursor_rate(c,e,35.)==extra,"Charge formation inherits the thermal R1 Arrhenius");
    require(charging_precursor_rate(c,e,-35.)==0. && charging_precursor_rate(c,e,0.)==0.,"Discharge/zero current formed charging precursor");
    e.charge_acceptance_fraction=0.;require(charging_precursor_rate(c,e,35.)==0.,"Disabled charging acceptance ignored");
    CurrentPoint points[]{{0.,-2.},{1.,2.},{2.,0.}};
    require(std::abs(positive_current_integral(e,{points,3},0.,2.)-1.5)<1e-15,"Positive charge integral at reversal");
    auto scene=fixture();scene.settings.duration_s=.1;
    auto& law=scene.cells[0].conversion;law.enabled=true;law.mass_kg=.004;law.degradation_rate_per_s=1e-8;
    law.reaction_activation_j_per_mol=100000.;law.charge_conversion_per_nominal_charge=2.;law.gas_compartment=0;
    scene.cells[0].electrical.charge_acceptance_fraction=1.;scene.cells[0].electrical.nominal_capacity_coulomb=35.*3600.;
    GasCompartment gas;gas.id="pore";gas.owner_cell=0;gas.volume_m3=1e-6;gas.initial_mass_kg=1e-6;gas.initial_temperature_k=300.;
    scene.gas_compartments={gas};Simulation charging(scene);charging.run_to_end();
    scene.cells[0].electrical.current_a=-35.;Simulation discharging(scene);discharging.run_to_end();
    require(std::abs(charging.cells()[0].damage-discharging.cells()[0].damage)<1e-12,"Charging spuriously accelerates R1 damage");
    double charged_stock=0.;for(const auto& node:charging.thermal_states())charged_stock+=node.healthy_charged_kg;
    require(charged_stock>1e-9,"CUDA source omits healthy charging stock");
    require(std::abs(charging.energy_balance_residual_j())<1e-8 && charging.released_energy_j()==0.,"Charging breaks heat neutrality");

    // With frozen Arrhenius, integrated positive charge, not number of steps,
    // determines the surviving virgin stock. Negligible Joule heating holds T.
    scene.cells[0].electrical.resistance_ohm=1e-12;scene.cells[0].electrical.min_resistance_ohm=1e-12;
    scene.cells[0].current_profile_a={{{0.,-2.}},{{1.,2.}},{{2.,0.}}};
    scene.cells[0].conversion.degradation_reference_k=300.;
    scene.cells[0].electrical.reference_temperature_k=300.;
    scene.cells[0].conversion.reaction_rate_per_s=1e-30;
    scene.settings.duration_s=2.;scene.settings.max_dt_s=2.;Simulation one(scene);one.run_to_end();
    scene.settings.max_dt_s=.037;Simulation split(scene);split.run_to_end();
    const double expected=-std::expm1(-2e-8);
    require(std::abs(one.cells()[0].damage-expected)<1e-13 &&
        std::abs(split.cells()[0].damage-expected)<1e-13,"R1 damage inherits charge/current reversal");
}
void charge_resistance_and_storage_budget() {
    ElectricalLaw p;p.resistance_ohm=.02;p.nominal_capacity_coulomb=10.;p.charge_log_slope=std::log(4.);
    CurrentPoint drive[]{{0.,1.},{10.,1.}};
    require(positive_current_integral(p,{drive,2},0.,10.)==10.,"Passed charge integral");
    require(electrical_charge_polarization_fraction(0.,0.)==0. &&
        electrical_charge_polarization_fraction(1.,0.)==0. &&
        electrical_charge_polarization_fraction(.75,.25)==.25,
        "Charging polarization must use actual healthy charged stock");
    require(electrical_charge_polarization_fraction(.75,.10)<electrical_charge_polarization_fraction(.75,.25),
        "Consumed charging precursor did not reduce polarization");
    ConversionLaw reaction;reaction.degradation_rate_per_s=0.;reaction.reaction_rate_per_s=1.;
    reaction.reaction_reference_k=300.;reaction.reaction_activation_j_per_mol=0.;
    ThermalState inventory;inventory.temperature_k=300.;inventory.reactant_kg=.003;
    inventory.activated_kg=inventory.healthy_charged_kg=.001;
    inventory.precursor_charge_energy_j=reaction.net_heat_j_per_kg*inventory.healthy_charged_kg;
    const double before_polarization=electrical_charge_polarization_fraction(inventory.reactant_kg,inventory.healthy_charged_kg);
    advance_material_inventory(reaction,inventory,1.,1.,0.,.5);
    const double after_polarization=electrical_charge_polarization_fraction(inventory.reactant_kg,inventory.healthy_charged_kg);
    require(after_polarization==before_polarization &&
        electrical_resistance(p,300.,after_polarization)==electrical_resistance(p,300.,before_polarization),
        "R2 consumed protected charge and changed polarization without R1");
    require(std::abs(electrical_resistance(p,p.reference_temperature_k,1.)-.08)<1e-12,
        "Charge log-slope does not scale the intact ohmic R");
    p.charge_log_slope=0.;
    require(electrical_resistance(p,p.reference_temperature_k,1.)==.02,"Zero charge slope must recover R0");

    auto scene=fixture();scene.settings.duration_s=1.;scene.settings.max_dt_s=.05;
    auto& cell=scene.cells[0];cell.electrical.current_a=1.;cell.electrical.nominal_capacity_coulomb=1.;
    cell.electrical.charge_acceptance_fraction=1.;
    cell.conversion.enabled=true;cell.conversion.mass_kg=.004;cell.conversion.net_heat_j_per_kg=0.;
    cell.conversion.degradation_rate_per_s=1e-30;cell.conversion.reaction_rate_per_s=1e-30;
    cell.conversion.charge_conversion_per_nominal_charge=2.;cell.conversion.gas_compartment=0;
    GasCompartment pore;pore.id="pore";pore.owner_cell=0;pore.volume_m3=1e-6;
    pore.initial_mass_kg=1e-6;pore.initial_temperature_k=300.;scene.gas_compartments={pore};
    cell.electrical.charge_log_slope=std::log(4.);
    Simulation grown(scene);grown.run_to_end();
    cell.electrical.charge_log_slope=0.;
    Simulation flat(scene);flat.run_to_end();
    require(grown.joule_energy_j()>flat.joule_energy_j()*1.2,"Charge-dependent R does not increase I²R");
    require(std::abs(flat.joule_energy_j()-.02)<1e-10,"Zero charge slope changed the ohmic baseline");
    require(std::abs(grown.energy_balance_residual_j())<1e-8 && std::abs(flat.energy_balance_residual_j())<1e-8,
        "Charge-dependent R breaks the thermal ledger");
    cell.electrical.charge_log_slope=std::log(4.);cell.electrical.charge_acceptance_fraction=0.;
    Simulation unaccepted(scene);unaccepted.run_to_end();
    require(std::abs(unaccepted.joule_energy_j()-flat.joule_energy_j())<1e-10,
        "Unaccepted charging current increased polarization without stored precursor");

    auto invalid=fixture();invalid.cells[0].electrical.charge_log_slope=1.;
    bool rejected=false;try{Simulation bad(invalid);}catch(const std::runtime_error&){rejected=true;}
    require(rejected,"Charge-dependent R without a nominal capacity was accepted");

    auto pay=fixture();pay.settings.duration_s=.2;pay.settings.max_dt_s=.01;pay.gas_model.reference_temperature_k=300.;
    auto& c=pay.cells[0];c.initial_temperature_k=300.;c.electrical.current_a=35.;c.electrical.resistance_ohm=1e-4;
    c.electrical.min_resistance_ohm=1e-6;c.electrical.reference_temperature_k=300.;
    c.electrical.reversible_voltage_floor_v=3.65;c.electrical.charge_acceptance_fraction=1.;
    c.electrical.nominal_capacity_coulomb=35.*3600.;
    c.voltage_profile_v={{{0.,4.2}},{{1.,4.2}}};
    auto& law=c.conversion;law.enabled=true;law.mass_kg=.004;law.net_heat_j_per_kg=200000.;
    law.degradation_rate_per_s=1e-12;law.degradation_reference_k=300.;law.degradation_activation_j_per_mol=40000.;
    law.reaction_rate_per_s=1e-30;law.reaction_reference_k=300.;law.reaction_activation_j_per_mol=100000.;
    law.charge_conversion_per_nominal_charge=10000.;law.gas_compartment=0;
    GasCompartment gas;gas.id="pore";gas.owner_cell=0;gas.volume_m3=1e-6;gas.initial_mass_kg=1e-6;gas.initial_temperature_k=300.;
    pay.gas_compartments={gas};
    Simulation capped(pay);capped.run_to_end();
    auto high=pay;high.cells[0].voltage_profile_v={{{0.,42.}},{{1.,42.}}};
    Simulation supplied(high);supplied.run_to_end();
    CurrentPoint cur[]{{0.,35.},{1.,35.}},volt[]{{0.,4.2},{1.,4.2}};
    const double budget=electrical_work_integral(c.electrical,{cur,2},{volt,2},0.,capped.time_s());
    const auto d=capped.process_diagnostics();
    require(supplied.process_diagnostics().electrical_chemical_input_j>d.electrical_chemical_input_j*1.05,
        "Electrical work does not constrain precursor storage");
    require(capped.joule_energy_j()+d.electrical_chemical_input_j<=budget+1e-6,
        "Joule heat plus chemical storage exceeded terminal electrical work");
    require(d.electrical_chemical_input_j>electrical_dissipative_budget(c.electrical,{cur,2},{volt,2},0.,capped.time_s()),
        "EMF work was incorrectly excluded from chemical storage");
    require(std::abs(d.thermal_residual_j)<1e-8 && std::abs(d.chemical_residual_j)<1e-9 &&
        capped.released_energy_j()<1e-12,"Paid charging invents heat or breaks ledgers");
    auto aging=pay;aging.cells[0].electrical.charge_acceptance_fraction=0.;aging.cells[0].electrical.current_a=0.;
    aging.cells[0].conversion.degradation_rate_per_s=.1;
    Simulation degraded(aging);degraded.run_to_end();
    require(degraded.thermal_states()[0].precursor_from_degradation_kg>0. &&
        degraded.process_diagnostics().electrical_chemical_input_j==0.,"Thermal degradation was electrically charged");
    pay.cells[0].voltage_profile_v={};pay.cells[0].electrical.reversible_voltage_floor_v=0.;
    bool missing_voltage=false;try{Simulation invalid(pay);}catch(const std::runtime_error&){missing_voltage=true;}
    require(missing_voltage,"Charge precursor appeared without a measurable electrical energy source");
}
void stored_charge_energy_reaction() {
    ConversionLaw p;p.mass_kg=.004;p.net_heat_j_per_kg=200000.;p.degradation_rate_per_s=.03;
    p.degradation_reference_k=300.;p.reaction_rate_per_s=.2;p.reaction_reference_k=300.;
    p.precursor_yield=.7;p.gas_chemical_fraction=.3;
    GasModel g;ThermalState initial;initial.temperature_k=300.;initial.reactant_kg=.004;
    auto whole=initial,split=initial;
    advance_conversion(p,g,whole,1.,2.,1.,0.,.08);
    for(int j=0;j<20;++j)advance_conversion(p,g,split,1.,.1,1.,j*.1,.08);
    require(std::abs(whole.activated_kg-split.activated_kg)<1e-15 &&
        std::abs(whole.precursor_charge_energy_j-split.precursor_charge_energy_j)<1e-11 &&
        std::abs(whole.electrical_chemical_input_j-split.electrical_chemical_input_j)<1e-11,
        "Exact mixed-source chemistry depends on time partition");
    // No gas mass in this fixture; count R3 reserve analytically from R2 heat.
    const double released=whole.released_energy_j/(1.-p.gas_chemical_fraction);
    require(std::abs(conversion_chemical(p,whole)+whole.sterilized_chemical_j+released-
        conversion_chemical(p,initial)-whole.electrical_chemical_input_j)<1e-10,"Mixed-source full chemical balance");
    const double input=whole.electrical_chemical_input_j;
    p.degradation_rate_per_s=0.;p.reaction_rate_per_s=10.;
    const double protected_charge=p.net_heat_j_per_kg*whole.healthy_charged_kg;
    advance_conversion(p,g,whole,1.,5.,1.,2.); // source/R1 OFF: only already released precursor burns
    require(whole.electrical_chemical_input_j==input && available_charge_energy(p,whole)<1e-12 &&
        std::abs(whole.precursor_charge_energy_j-protected_charge)<1e-12 &&
        whole.released_energy_j>split.released_energy_j,"Available charge must burn; protected charge must remain");
}
void cuda_charged_precursor_releases_after_off() {
    auto scene=fixture();scene.settings={.duration_s=1.5,.max_dt_s=.02,.output_interval_s=.1,.stability_factor=.4};
    scene.gas_model.reference_temperature_k=300.;scene.gas_model.split_transport=true;
    scene.gas_model.cuda_network_transport=true;
    auto& cell=scene.cells[0];cell.current_profile_a={{{0.,35.}},{{.49,35.}},{{.5,0.}},{{1.5,0.}}};
    cell.voltage_profile_v={{{0.,5.}},{{1.5,5.}}};
    cell.electrical.charge_acceptance_fraction=1.;cell.electrical.nominal_capacity_coulomb=126000.;
    auto& c=cell.conversion;c.enabled=true;c.mass_kg=.004;c.net_heat_j_per_kg=200000.;
    c.degradation_rate_per_s=.01;c.degradation_reference_k=300.;c.degradation_activation_j_per_mol=40000.;
    c.reaction_rate_per_s=.4;c.reaction_reference_k=300.;c.reaction_activation_j_per_mol=100000.;
    c.charge_conversion_per_nominal_charge=200.;c.gas_yield=.1;c.gas_chemical_fraction=.3;c.gas_compartment=0;
    GasCompartment g;g.id="inside";g.owner_cell=0;g.volume_m3=1e-6;
    g.initial_mass_kg=1e-6;g.initial_temperature_k=300.;scene.gas_compartments={g};
    Simulation sim(scene);while(sim.time_s()<.5-1e-12)sim.step(.5-sim.time_s());
    const auto before=sim.process_diagnostics();const double released=sim.released_energy_j();
    sim.run_to_end();const auto after=sim.process_diagnostics();
    require(before.electrical_chemical_input_j>0. && after.electrical_chemical_input_j==before.electrical_chemical_input_j,
        "CUDA chemical storage was lost/created after source OFF");
    require(sim.released_energy_j()>released && after.gas[0].chemical_j>before.gas[0].chemical_j,
        "CUDA stored precursor stopped reacting or lost R3 reserve after OFF");
    require(std::abs(after.thermal_residual_j)<1e-7 && std::abs(after.chemical_residual_j)<1e-7 &&
        std::abs(after.mass_residual_kg)<1e-12,"CUDA charging/R2/gas full ledger");
    const auto mesh=build_thermal_mesh(scene);std::vector<ThermalState> reference;
    for(int tile:{64,128,256}) {
        CudaSolver solver(scene,mesh,tile);RuntimeParameters runtime;
        for(int j=0;j<10;++j)solver.step(j*.001,.001,.4,runtime);
        std::vector<ThermalState> field;solver.download_field(field);
        if(reference.empty())reference=field;
        for(std::size_t j=0;j<field.size();++j)require(field[j].stored_energy_j==reference[j].stored_energy_j &&
            field[j].precursor_charge_energy_j==reference[j].precursor_charge_energy_j &&
            field[j].electrical_chemical_input_j==reference[j].electrical_chemical_input_j &&
            field[j].precursor_from_charge_kg==reference[j].precursor_from_charge_kg,
            "CUDA charge chemistry depends on work tile size");
        for(std::size_t j=0;j<field.size();++j)require(field[j].healthy_charged_kg==reference[j].healthy_charged_kg &&
            field[j].degraded_mass_kg==reference[j].degraded_mass_kg,"CUDA separated health/charge depends on tile size");
    }
}
void bounded_temperature_resistance() {
    auto scene=fixture();auto& c=scene.cells[0];c.initial_temperature_k=500.;
    c.voltage_profile_v={{{0.,2.}},{{2.,2.}}};
    auto& law=c.electrical;law.reference_temperature_k=300.;
    law.temperature_log_response.count=3;
    for(int i=0;i<3;++i) {
        law.temperature_log_response.temperature_k[i]=300.+i*100.;
        law.temperature_log_response.value[i]=i==0?0.:1.;
    }
    require(electrical_resistance(law,500.)==electrical_resistance(law,2000.),"Electrical table extrapolated a hot exponential");
    law.charge_log_slope=2.;
    require(std::abs(electrical_resistance(law,500.,.2)/electrical_resistance(law,500.,0.)-std::exp(.4))<1e-14,
        "Bounded thermal response erased stored-charge polarization");
    law.charge_log_slope=0.;
    Simulation bounded(scene);bounded.run_to_end();
    const double expected=35.*35.*.02*std::exp(1.)*2.;
    require(std::abs(bounded.joule_energy_j()-expected)<1e-9,"Bounded R law does not produce actual Kirchhoff I2R");
    require(bounded.joule_energy_j()<140. && std::abs(bounded.energy_balance_residual_j())<1e-8,
        "Bounded R lost electrical or thermal balance");
    auto unbounded=scene;unbounded.cells[0].electrical.temperature_log_response={};
    unbounded.cells[0].electrical.temperature_log_slope_per_k=.01;
    bool rejected=false;
    try {Simulation bad(unbounded);bad.step(.01);}catch(const std::runtime_error& e) {
        rejected=std::string(e.what()).find("flags=256")!=std::string::npos;
    }
    require(rejected,"Strict UI was relaxed instead of changing the constitutive R law");
    auto invalid=scene;invalid.cells[0].electrical.temperature_log_response.value[0]=.1;
    rejected=false;try {Simulation bad(invalid);}catch(const std::runtime_error&){rejected=true;}
    require(rejected,"Electrical table changed the reference resistance silently");
    std::cout<<"bounded electrical temperature law: actual I2R, stored-charge factor and strict UI pass\n";
}
void products_do_not_store_polarization() {
    ElectricalLaw e;e.resistance_ohm=.02;e.charge_log_slope=8.;e.product_conductivity_ratio=.6;
    ConversionLaw c;c.enabled=true;
    const double residue=electrical_mixture_conductivity(e,c,298.15,0.,0.,1.,1.,0.);
    require(std::abs(residue-.6/.02)<1e-13,"Products acquired a healthy charge polarization");
    // Vanishing charged traces cannot impose their SOC on the finite residue.
    const double trace=electrical_mixture_conductivity(e,c,298.15,0.,1e-20,1.,1.,1e-20);
    require(std::abs(trace-residue)<1e-13,"Tiny remaining Bc polarizes all condensed residue");
    const double mixed=electrical_mixture_conductivity(e,c,298.15,.3,.2,.5,1.,.2);
    const double expected=.5/(.02*std::exp(8.*.4))+.6*.5/.02;
    require(std::abs(mixed-expected)<1e-13,"Healthy and product conductivities do not mix in parallel");
    e.charge_log_slope=0.;
    require(std::abs(electrical_mixture_conductivity(e,c,298.15,.3,.2,.5,1.,.2)-
        electrical_mixture_factor(e,c,.3,.2,.5,1.,.2)/.02)<1e-13,"Unpolarized mixture changed");
    e.charge_log_slope=8.;
    require(std::abs(electrical_mixture_conductivity(e,c,298.15,.8,.2,0.,1.,.2)-
        1./electrical_resistance(e,298.15,.2))<1e-13,"Healthy-only charging law changed");
}
void voltage_compliance() {
    ElectricalLaw law;law.current_a=2.;
    const CurrentPoint voltage[]{{0.,1.},{2.,3.}};
    const auto whole=compliant_interval(law,{}, {voltage,2},1.,0.,2.);
    const auto a=compliant_interval(law,{}, {voltage,2},1.,0.,.7);
    const auto b=compliant_interval(law,{}, {voltage,2},1.,.7,1.3);
    require(std::abs(whole.charge_c-3.5)<1e-14 && std::abs(whole.i2_a2_s-19./3.)<1e-14 &&
        std::abs(whole.work_j-22./3.)<1e-14 && whole.limited_time_s==1.,"Analytic compliance crossing");
    require(std::abs(a.charge_c+b.charge_c-whole.charge_c)<1e-14 &&
        std::abs(a.i2_a2_s+b.i2_a2_s-whole.i2_a2_s)<1e-14 &&
        std::abs(a.work_j+b.work_j-whole.work_j)<1e-14,"Compliance depends on time partition");
    law.current_a=1.;law.reversible_voltage_floor_v=1.;
    const CurrentPoint low[]{{0.,0.},{2.,2.}};
    const auto floor=compliant_interval(law,{}, {low,2},1.,0.,2.);
    require(std::abs(floor.charge_c-.5)<1e-14 && std::abs(floor.i2_a2_s-1./3.)<1e-14 &&
        std::abs(floor.work_j-5./6.)<1e-14,"Compliance below reversible floor");
    for(int count:{1,32}) {
        auto scene=fixture();auto c=scene.cells[0];c.electrical.voltage_limited_current=true;
        c.electrical.current_a=2.;c.electrical.resistance_ohm=1.;c.electrical.max_resistance_ohm=2.;
        c.voltage_profile_v={{{0.,1.}},{{2.,3.}}};c.electrical.nominal_capacity_coulomb=10.;
        scene.cells.clear();for(int j=0;j<count;++j){c.id="battery-"+std::to_string(j);c.position_m.x=j*.03;scene.cells.push_back(c);}
        Simulation sim(scene);sim.run_to_end();
        require(std::abs(sim.joule_energy_j()-count*19./3.)<1e-8,"Compliant Kirchhoff Joule integral or batch size");
        for(const auto& e:sim.electrical_states())require(std::abs(e.positive_charge_c-3.5)<1e-11 &&
            std::abs(e.terminal_work_j-22./3.)<1e-11 && std::abs(e.voltage_limited_time_s-1.)<1e-11,
            "CUDA actual charge/work ledger uses commanded current");
        require(std::abs(sim.energy_balance_residual_j())<1e-8,"Compliant current thermal balance");
    }
    auto scene=fixture();auto& c=scene.cells[0];c.electrical.voltage_limited_current=true;
    c.electrical.current_a=2.;c.electrical.resistance_ohm=1.;c.electrical.max_resistance_ohm=10.;
    c.electrical.nominal_capacity_coulomb=1.;
    c.voltage_profile_v={{{0.,1.}},{{2.,1.}}};Simulation sim(scene);
    for(int j=0;j<20;++j){const auto before=sim.electrical_states()[0];sim.step(.01);
        const auto e=sim.electrical_states()[0];
        require(std::abs(e.resistance_ohm-1.)<1e-11 && e.positive_charge_c>before.positive_charge_c,
            "Passed charge changed resistance without precursor chemistry");}
    std::cout<<"voltage compliance: analytic branches, actual Q/work, 32 independent batteries pass\n";
}
void rc_relaxation_and_ledgers() {
    // 1. Analytical partition invariance, work-heat-storage conservation, and AC/DC asymptotics
    ElectricalLaw law;
    law.enabled = true;
    law.resistance_ohm = .0460467;
    law.polarization_resistance_fraction = .561602;
    law.polarization_tau_s = 60.;
    const double alpha = law.polarization_resistance_fraction, tau = law.polarization_tau_s;
    const double r0 = (1. - alpha) * law.resistance_ohm, r1 = alpha * law.resistance_ohm;
    const CurrentPoint ramp[]{{0., -10.}, {3., 15.}, {12., 0.}, {80., 0.}};
    const CurrentView view{ramp, 4};

    const auto full = rc_current_interval(law, view, 4., 0., 80.);
    double z = 4., eff = 0., delta_norm = 0.;
    const double cuts[]{0., 1e-6, .04, .1, 1.7, 3., 7.5, 12., 25., 80.};
    for (int k = 0; k < 9; ++k) {
        const auto part = rc_current_interval(law, view, z, cuts[k], cuts[k + 1] - cuts[k]);
        z = part.z_end_a;
        eff += part.effective_i2_a2_s;
        delta_norm += part.normalized_delta_energy_a2_s;
    }
    require(std::abs(z - full.z_end_a) < 1e-13 &&
                std::abs(eff - full.effective_i2_a2_s) < 1e-11 * (1. + full.effective_i2_a2_s) &&
                std::abs(delta_norm - full.normalized_delta_energy_a2_s) < 1e-12,
            "RC analytical integral depends on step partition");

    // Exact segment energy identity across 14 decades of h/tau (including Taylor/closed-form crossovers):
    // R_tot * ((1-alpha)*int I^2 + alpha*int z^2) + dE_C1 == int (I^2*R0 + I*R1*z) dt.
    for (double x : {1e-8, 1e-4, .04, .06, .09, .11, 1., 20., 1e5}) {
        const double h = x * tau;
        ElectricalLaw step_law = law;
        const CurrentPoint seg[]{{0., 8.}, {h, -3.}};
        const auto rc = rc_current_interval(step_law, {seg, 2}, 5., 0., h);
        // Numerical Simpson check on 2000 subintervals for independent verification of int I*z dt when x <= 20
        if (x <= 20.) {
            double work_iz = 0., z_cur = 5.;
            const int n = 2000;
            const double dh = h / n;
            for (int j = 0; j < n; ++j) {
                const double t0 = j * dh, t1 = (j + 1) * dh, tm = .5 * (t0 + t1);
                const double ia = 8. - 11. * (t0 / h), im = 8. - 11. * (tm / h), ib = 8. - 11. * (t1 / h);
                double zm = 0., ze = 0., dummy = 0.;
                rc_linear_segment(z_cur, ia, im, .5 * dh, tau, zm, dummy);
                rc_linear_segment(z_cur, ia, ib, dh, tau, ze, dummy);
                work_iz += (dh / 6.) * (ia * z_cur + 4. * im * zm + ib * ze);
                z_cur = ze;
            }
            const double lhs = law.resistance_ohm * rc.effective_i2_a2_s +
                               law.resistance_ohm * rc.normalized_delta_energy_a2_s;
            const double rhs = r0 * rc.i2_a2_s + r1 * work_iz;
            require(std::abs(lhs - rhs) < 1e-10 * (1. + std::abs(rhs)),
                    "RC segment violates exact Thevenin work-heat-storage identity");
        }
    }

    // Zero-mean rapid AC regen cycle (1 s +10 A, 1 s -10 A vs tau = 60 s): heats at ~R0, not R0+R1!
    std::vector<CurrentPoint> ac;
    for (int k = 0; k <= 40; ++k)
        ac.push_back({double(k), (k % 2 == 0) ? 10. : -10.});
    const auto ac_rc = rc_current_interval(law, {ac.data(), int(ac.size())}, 0., 0., 40.);
    require(ac_rc.effective_i2_a2_s < .46 * ac_rc.i2_a2_s,
            "Rapid zero-mean regen cycle heated slow diffusion R1 branch");

    // 2. Real CUDA pulse + rest relaxation + strict terminal voltage budget
    auto scene = fixture();
    scene.settings.duration_s = 310.;
    scene.settings.max_dt_s = 2.;
    auto& c = scene.cells[0];
    c.heat_capacity_j_per_k = 100.;
    c.electrical.current_a = 0.;
    c.electrical.resistance_ohm = .0460467;
    c.electrical.polarization_resistance_fraction = alpha;
    c.electrical.polarization_tau_s = tau;
    c.electrical.reversible_voltage_floor_v = 3.6;
    c.current_profile_a = {{{0., 10.}}, {{10., 10.}}, {{10. + 1e-6, 0.}}, {{310., 0.}}};
    // Supply exact upper-envelope terminal voltage during [0, 10 s] and 3.6 V (zero work) during rest:
    const double u_end_10s = 3.6 + 10. * r0 + 10. * r1 * (1. - std::exp(-10. / tau)) + 1e-4;
    c.voltage_profile_v = {{{0., u_end_10s}}, {{10. + 1e-6, u_end_10s}}, {{10. + 2e-6, 3.6}}, {{310., 3.6}}};

    Simulation sim(scene);
    while (sim.time_s() < 10. - 1e-9)
        sim.step(std::min(2., 10. - sim.time_s()));
    const double ex10 = std::exp(-10. / tau);
    const double z10 = 10. * (1. - ex10);
    const double z2_10 = 100. * (10. - 2. * tau * (1. - ex10) + .5 * tau * (1. - ex10 * ex10));
    const double q10_expected = 100. * 10. * r0 + z2_10 * r1;
    const double ec1_10_expected = .5 * tau * r1 * z10 * z10;
    const auto e10 = sim.electrical_states()[0];
    require(std::abs(sim.joule_energy_j() - q10_expected) < 1e-4 &&
                std::abs(e10.polarization_energy_j - ec1_10_expected) < 1e-4,
            "CUDA 10 s pulse Joule or stored RC energy differs from analytical solution");

    // Continue through 300 s of zero-current rest: stored polarization energy dissipates into voxels!
    sim.run_to_end();
    const double q_end_expected = q10_expected + ec1_10_expected * (1. - std::exp(-600. / tau));
    require(sim.joule_energy_j() > q10_expected + 1.8 &&
                std::abs(sim.joule_energy_j() - q_end_expected) < 2e-4,
            "CUDA post-pulse RC relaxation did not release stored concentration-gradient energy");
    require(std::abs(sim.energy_balance_residual_j()) < 1e-8,
            "CUDA RC pulse+rest violated strict thermal energy ledger");

    // 3. Strict UI rejection when terminal voltage is below I*R0 + U1(t), and parameter validation
    auto underpaid = scene;
    underpaid.cells[0].voltage_profile_v = {{{0., 3.6 + 10. * r0 * .9}}, {{310., 3.6 + 10. * r0 * .9}}};
    bool rejected = false;
    try {
        Simulation bad(underpaid);
        bad.step(1.);
    } catch (const std::runtime_error& err) {
        rejected = std::string(err.what()).find("flags=256") != std::string::npos;
    }
    require(rejected, "RC model waived strict terminal electrical work bound");

    for (std::pair<double, double> bad_rc :
         std::initializer_list<std::pair<double, double>>{{-.1, 10.}, {1., 10.}, {.5, 0.}, {0., 10.}, {.5, -1.}}) {
        auto invalid = scene;
        invalid.cells[0].electrical.polarization_resistance_fraction = bad_rc.first;
        invalid.cells[0].electrical.polarization_tau_s = bad_rc.second;
        rejected = false;
        try {
            Simulation bad(invalid);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        require(rejected, "Invalid RC parameter pair was accepted");
    }
    std::cout << "1-RC relaxation: analytical partitions, rapid AC filter, CUDA pulse+rest heat and strict UI pass\n";
}

void peltier_entropy_and_physics_modules() {
    // 1. Reversible Peltier endothermic discharge cooling vs exothermic charge heating + First-Law ledger
    auto cool_scene = fixture();
    cool_scene.settings.duration_s = 10.;
    cool_scene.settings.max_dt_s = .5;
    auto& bc = cool_scene.cells[0];
    bc.heat_capacity_j_per_k = 1000.;
    bc.initial_temperature_k = 300.;
    bc.electrical.resistance_ohm = .01;
    bc.electrical.current_a = -2.; // 2 A discharge: I^2 R = 0.04 W, Peltier = -2 * 300 * 0.0005 = -0.30 W -> net cooling!
    bc.electrical.entropic_v_per_k = .0005; // +0.5 mV/K
    bc.electrical.nominal_capacity_coulomb = 100.;
    bc.electrical.initial_soc_fraction = .5;

    Simulation dis(cool_scene);
    dis.run_to_end();
    require(dis.reversible_energy_j() < -2.99 && dis.joule_energy_j() > .39 &&
                dis.cells()[0].temperature_k < 300. - 2.5e-3,
            "Discharge with positive dU_oc/dT did not produce net endothermic Peltier cooling");
    require(std::abs(dis.energy_balance_residual_j()) < 1e-8,
            "Endothermic Peltier cooling violated First-Law thermal energy ledger");
    require(std::abs(dis.electrical_states()[0].coulomb_soc - .3) < 1e-12,
            "Coulombic SOC did not track signed discharge integral");

    // Checkpoint v12 round-trip mid-trajectory + SOC capacity clamp at 0
    auto clamp_scene = cool_scene;
    clamp_scene.settings.duration_s = 40.; // -80 C requested from 50 C available (SOC=0.5 * 100 C) -> clamps at -50 C!
    Simulation full_clamp(clamp_scene);
    while (full_clamp.time_s() < 15. - 1e-9)
        full_clamp.step(std::min(.5, 15. - full_clamp.time_s()));
    const auto saved_v12 = full_clamp.save_checkpoint("peltier-v12-contract");
    full_clamp.run_to_end();

    Simulation restored_v12(clamp_scene);
    restored_v12.restore_checkpoint(saved_v12, "peltier-v12-contract");
    restored_v12.run_to_end();
    require(std::abs(full_clamp.reversible_energy_j() - restored_v12.reversible_energy_j()) < 1e-12 &&
                std::abs(full_clamp.cells()[0].temperature_k - restored_v12.cells()[0].temperature_k) < 1e-12,
            "cuda-state-v12 Peltier checkpoint diverged");
    require(std::abs(full_clamp.electrical_states()[0].coulomb_soc) < 1e-14 &&
                std::abs(full_clamp.reversible_energy_j() - (-50. * 300. * .0005)) < .02,
            "Peltier reversible heat was not bounded by remaining capacity at SOC = 0");

    // Tabulated SOC-dependent entropy curve with sign reversal (negative at low SOC, positive at high SOC)
    auto tab_scene = cool_scene;
    tab_scene.cells[0].electrical.entropic_v_per_k = 0.;
    tab_scene.cells[0].electrical.entropic_soc_response.count = 3;
    tab_scene.cells[0].electrical.entropic_soc_response.temperature_k[0] = 0.;
    tab_scene.cells[0].electrical.entropic_soc_response.value[0] = -.0004;
    tab_scene.cells[0].electrical.entropic_soc_response.temperature_k[1] = .5;
    tab_scene.cells[0].electrical.entropic_soc_response.value[1] = 0.;
    tab_scene.cells[0].electrical.entropic_soc_response.temperature_k[2] = 1.;
    tab_scene.cells[0].electrical.entropic_soc_response.value[2] = .0004;
    tab_scene.cells[0].electrical.initial_soc_fraction = .15;
    Simulation low_soc_dis(tab_scene);
    low_soc_dis.run_to_end();
    require(low_soc_dis.reversible_energy_j() > 0. && std::abs(low_soc_dis.energy_balance_residual_j()) < 1e-8,
            "Negative low-SOC dU_oc/dT should be exothermic under discharge");

    // 2. Explicit PhysicsModules ablation on IDENTICAL presets without modifying material laws:
    // (a) joule_heating = false isolates pure reversible Peltier cooling (joule == 0)
    auto pure_peltier = cool_scene;
    pure_peltier.settings.modules.joule_heating = false;
    Simulation pure_p(pure_peltier);
    pure_p.run_to_end();
    require(pure_p.joule_energy_j() == 0. && pure_p.reversible_energy_j() < -2.99 &&
                std::abs(pure_p.energy_balance_residual_j()) < 1e-8,
            "Disabling joule_heating module did not isolate pure Peltier heat");

    // (b) peltier_entropy = false disables reversible heat while preserving exact I^2 R
    auto pure_joule = cool_scene;
    pure_joule.settings.modules.peltier_entropy = false;
    Simulation pure_j(pure_joule);
    pure_j.run_to_end();
    require(pure_j.reversible_energy_j() == 0. && std::abs(pure_j.joule_energy_j() - .4) < 1e-12 &&
                std::abs(pure_j.energy_balance_residual_j()) < 1e-8,
            "Disabling peltier_entropy module did not zero reversible heat");

    // (c) rc_relaxation = true vs false on HG2 1-RC parameters (10 A for 10 s: ~22.3 J vs 46.05 J)
    auto hg2_pulse = fixture();
    hg2_pulse.settings.duration_s = 10.;
    hg2_pulse.settings.max_dt_s = .5;
    hg2_pulse.cells[0].heat_capacity_j_per_k = 500.;
    hg2_pulse.cells[0].electrical.current_a = 10.;
    hg2_pulse.cells[0].electrical.resistance_ohm = .0460467;
    hg2_pulse.cells[0].electrical.polarization_resistance_fraction = .561602;
    hg2_pulse.cells[0].electrical.polarization_tau_s = 60.;
    Simulation hg2_rc_on(hg2_pulse);
    hg2_rc_on.run_to_end();
    Simulation hg2_rc_off(hg2_pulse);
    auto m_no_rc = hg2_rc_off.physics_modules();
    m_no_rc.rc_relaxation = false;
    hg2_rc_off.set_physics_modules(m_no_rc);
    // Also verify battery-simulation-v3 checkpoint preserves custom PhysicsModules!
    hg2_rc_off.step(.5);
    const auto saved_v3 = hg2_rc_off.save_checkpoint("custom-modules-v3");
    Simulation hg2_rc_off_restored(hg2_pulse);
    hg2_rc_off_restored.restore_checkpoint(saved_v3, "custom-modules-v3");
    require(!hg2_rc_off_restored.physics_modules().rc_relaxation,
            "battery-simulation-v3 checkpoint lost custom PhysicsModules state");
    hg2_rc_off_restored.run_to_end();
    require(hg2_rc_on.joule_energy_j() < 21.5 &&
                std::abs(hg2_rc_off_restored.joule_energy_j() - 46.0467) < 1e-6 &&
                std::abs(hg2_rc_off_restored.energy_balance_residual_j()) < 1e-10,
            "Toggling rc_relaxation off did not recover exact DC R_tot Joule dissipation");

    // (d) temperature_impedance = false freezes R at R(T_ref) even at elevated T
    auto temp_r = fixture();
    temp_r.cells[0].initial_temperature_k = 340.;
    temp_r.cells[0].heat_capacity_j_per_k = 1e6;
    temp_r.cells[0].electrical.reference_temperature_k = 300.;
    temp_r.cells[0].electrical.temperature_log_slope_per_k = -.02;
    Simulation r_var(temp_r), r_frozen(temp_r);
    auto m_no_rt = r_frozen.physics_modules();
    m_no_rt.temperature_impedance = false;
    r_frozen.set_physics_modules(m_no_rt);
    r_var.run_to_end();
    r_frozen.run_to_end();
    require(std::abs(r_frozen.joule_energy_j() - 35. * 35. * .02 * 2.) < 1e-8 &&
                r_var.joule_energy_j() < .6 * r_frozen.joule_energy_j(),
            "Disabling temperature_impedance module did not freeze R(T_ref)");

    // (d2) soc_log_response analytical discharge integral, checkpoint parity, and soc_impedance = false toggle
    {
        auto soc_r = fixture();
        soc_r.settings.duration_s = 2.;
        soc_r.settings.max_dt_s = .002;
        soc_r.settings.output_interval_s = .1;
        soc_r.cells[0].heat_capacity_j_per_k = 500.;
        soc_r.cells[0].electrical.current_a = -35.; // discharge from SOC = 1.0 -> 0.0 over 2 s (70 C)
        soc_r.cells[0].electrical.nominal_capacity_coulomb = 70.;
        soc_r.cells[0].electrical.initial_soc_fraction = 1.;
        soc_r.cells[0].electrical.soc_log_response.count = 2;
        soc_r.cells[0].electrical.soc_log_response.temperature_k[0] = 0.;
        soc_r.cells[0].electrical.soc_log_response.value[0] = std::log(3.);
        soc_r.cells[0].electrical.soc_log_response.temperature_k[1] = 1.;
        soc_r.cells[0].electrical.soc_log_response.value[1] = 0.;
        const double expected_base_j = 35. * 35. * .02 * 2.;
        const double expected_soc_j = expected_base_j * (3. - 1.) / std::log(3.);
        Simulation s_on(soc_r), s_off(soc_r), s_split(soc_r);
        auto m_no_soc = s_off.physics_modules();
        m_no_soc.soc_impedance = false;
        s_off.set_physics_modules(m_no_soc);
        s_on.run_to_end();
        s_off.run_to_end();
        while (s_split.time_s() + 1e-12 < 1.)
            s_split.advance();
        const auto saved = s_split.save_checkpoint("soc-test");
        Simulation s_resumed(soc_r);
        s_resumed.restore_checkpoint(saved, "soc-test");
        s_resumed.run_to_end();
        require(std::abs(s_off.joule_energy_j() - expected_base_j) < 1e-8 &&
                    std::abs(s_on.joule_energy_j() - expected_soc_j) < .06 &&
                    std::abs(s_on.joule_energy_j() - s_resumed.joule_energy_j()) < 1e-11 &&
                    std::abs(s_on.energy_balance_residual_j()) < 1e-8,
                "SOC impedance response failed analytical integral, toggle ablation, or checkpoint parity");
    }

    // (e) solid_runaway, internal_short, and gas_combustion toggles
    auto tr = fixture();
    tr.settings.duration_s = 1.;
    tr.settings.max_dt_s = .05;
    tr.gas_model.reference_temperature_k = 300.;
    tr.gas_model.split_transport = true;
    tr.gas_model.cuda_network_transport = true;
    auto& tc = tr.cells[0];
    tc.electrical.enabled = false;
    tc.heat_capacity_j_per_k = 200.;
    tc.initial_temperature_k = 520.;
    tc.conversion.enabled = true;
    tc.conversion.mass_kg = .004;
    tc.conversion.reactant_cp = tc.conversion.activated_cp = tc.conversion.residue_cp = 1000.;
    tc.conversion.net_heat_j_per_kg = 4e5;
    tc.conversion.full_charge_energy_j = 5000.;
    tc.conversion.initial_precursor_fraction = .4;
    tc.conversion.initial_charged_fraction = .5;
    tc.conversion.reaction_reference_k = 500.;
    tc.conversion.reaction_rate_per_s = .5;
    tc.conversion.degradation_reference_k = 500.;
    tc.conversion.degradation_rate_per_s = .5;
    tc.conversion.internal_short_enabled = true;
    tc.conversion.internal_short_onset = .1;
    tc.conversion.internal_short_full = .3;
    tc.conversion.internal_short_time_s = .5;
    tc.conversion.gas_yield = .2;
    tc.conversion.gas_chemical_fraction = .5;
    tc.conversion.gas_compartment = 0;
    GasCompartment gc;
    gc.id = "headspace";
    gc.owner_cell = 0;
    gc.volume_m3 = 1e-6;
    gc.initial_mass_kg = 2e-4;
    gc.initial_temperature_k = 650.;
    gc.initial_oxidizer_mass_fraction = .232;
    gc.reaction_reference_k = 600.;
    gc.reaction_rate_per_s = 2.;
    tr.gas_compartments = {gc};

    Simulation full_tr(tr), no_r3(tr), no_isc(tr), no_solid(tr);
    {
        auto m = no_r3.physics_modules();
        m.gas_combustion = false;
        no_r3.set_physics_modules(m);
    }
    {
        auto m = no_isc.physics_modules();
        m.internal_short = false;
        no_isc.set_physics_modules(m);
    }
    {
        auto m = no_solid.physics_modules();
        m.solid_runaway = false;
        m.internal_short = false;
        m.gas_combustion = false;
        no_solid.set_physics_modules(m);
    }
    full_tr.run_to_end();
    no_r3.run_to_end();
    no_isc.run_to_end();
    no_solid.run_to_end();

    const auto d_full = full_tr.process_diagnostics();
    const auto d_no_r3 = no_r3.process_diagnostics();
    require(d_full.gas[0].released_energy_j > 10. && d_no_r3.gas[0].released_energy_j == 0.,
            "Disabling gas_combustion module did not suppress R3 gas oxidation");
    require(no_r3.released_energy_j() > no_isc.released_energy_j() + 200.,
            "Disabling internal_short module did not suppress ISC energy release");
    require(no_solid.released_energy_j() == 0. && d_full.thermal_residual_j < 1e-8 &&
                std::abs(d_no_r3.thermal_residual_j) < 1e-8 &&
                std::abs(no_isc.energy_balance_residual_j()) < 1e-8 &&
                std::abs(no_solid.energy_balance_residual_j()) < 1e-8,
            "Physics module ablations violated zero-release or First-Law conservation");

    std::cout << "Peltier entropy & modular PhysicsModules switches: cooling/heating, SOC clamp, v12/v3 checkpoints and all 8 ablations pass\n";
}
int main(){try{peltier_entropy_and_physics_modules();rc_relaxation_and_ledgers();passive_resistive_heater();products_do_not_store_polarization();bounded_temperature_resistance();voltage_compliance();cuda_charged_precursor_releases_after_off();stored_charge_energy_reaction();completed_drive_profiles();analytic_and_mesh();profile_and_resistance();mixed_energy_and_tiles();heat_neutral_charging();kirchhoff_axes_and_paths();finite_product_conductivity();voltage_work_bound();charge_resistance_and_storage_budget();
    std::cout<<"Kirchhoff/Joule: KCL, series/parallel local heat, finite products, exact current profiles, mesh/block invariance and ledgers pass\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
