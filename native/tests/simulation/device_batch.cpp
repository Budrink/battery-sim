#include "battery_native/simulation/simulation.hpp"
#include "battery_native/mechanics/shell_opening.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace battery;
namespace {
void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
void near(double a, double b, const char* message) {
    require(std::isfinite(a) && std::isfinite(b) && std::abs(a-b) <= 1e-10*std::max({1.,std::abs(a),std::abs(b)}), message);
}
Scenario fixture() {
    Scenario s;
    s.settings.duration_s = 2.; s.settings.max_dt_s = .05;
    s.settings.minimum_dt_s = .005; s.settings.output_interval_s = .3;
    auto& m = s.gas_model;
    m.split_transport = m.cuda_kawasaki_transport = m.cuda_batched_transport = true;
    m.cuda_network_transport = m.averaged_network_transport = true;
    m.coupled_gas_films = m.joint_gas_surface_mixing = m.implicit_network_mixing = true;
    m.coupled_transport_interval_s = .05;
    CellConfig c; c.id = "heater"; c.is_battery = false;
    c.dimensions_m = {.02,.01,.01}; c.thermal_divisions = {2,1,1};
    c.heat_capacity_j_per_k = 45.; c.initial_temperature_k = 300.;
    c.electrical.enabled = true; c.electrical.resistance_ohm = 1.;
    c.electrical.min_resistance_ohm = c.electrical.max_resistance_ohm = 1.;
    s.cells = {c};
    HeatingProtocol h; h.id = "ramp"; h.heater_id = h.sensor_id = "heater";
    h.heater_object = h.sensor_object = 0; h.initial_temperature_k = 300.;
    h.ramp_k_per_s = .1; h.feedforward_w = 4.5; h.proportional_w_per_k = 2.;
    h.cutoff_temperature_k = 300.05; h.cutoff_rate_k_per_s = 0.; s.heating_protocols = {h};
    for (int i=0;i<2;++i) {
        GasCompartment g; g.id = "gas-"+std::to_string(i); g.volume_m3 = .001;
        g.initial_mass_kg = .001; g.initial_temperature_k = i ? 300. : 350.;
        s.gas_compartments.push_back(g);
    }
    GasChannel e; e.id = "passage"; e.from = 0; e.to = 1; e.passage = true;
    e.area_m2 = 1e-7; e.discharge_coefficient = .7; s.gas_channels = {e};
    return s;
}
void enable(Simulation& s) { s.set_thermal_monte_carlo(true); s.set_colored_kawasaki(true); }
void compare(const Simulation& a, const Simulation& b) {
    require(a.step_count() == b.step_count(), "Batch changed physical step count");
    near(a.time_s(), b.time_s(), "Batch changed physical time");
    near(a.joule_energy_j(), b.joule_energy_j(), "Batch changed electrical energy");
    near(a.cells()[0].temperature_k, b.cells()[0].temperature_k, "Batch changed heater temperature");
    if (a.events().size() != b.events().size()) {
        for (const auto* sim : {&a,&b}) {
            std::cerr << "events " << sim->events().size() << '\n';
            for (const auto& e : sim->events()) std::cerr << e.time_s << ' ' << e.kind << ' ' << e.entity_id << '\n';
        }
        throw std::runtime_error("Batch dropped events");
    }
    for (std::size_t i=0;i<a.events().size();++i) {
        require(a.events()[i].kind == b.events()[i].kind, "Batch reordered events");
        near(a.events()[i].time_s,b.events()[i].time_s,"Batch shifted event time");
    }
    near(a.heating_protocol_states()[0].cutoff_time_s, b.heating_protocol_states()[0].cutoff_time_s, "Batch cutoff differs");
    near(a.cell_temperature_observation().mean_k()[0], b.cell_temperature_observation().mean_k()[0], "Batch lost one-second observations");
    const auto x=a.process_diagnostics(), y=b.process_diagnostics();
    const auto checkpoint=a.save_checkpoint("read-only-mechanical-observation");
    std::vector<ShellDamageState> da, db;
    std::vector<double> pa, pb;
    a.download_shell_load_observation(da,pa);
    b.download_shell_load_observation(db,pb);
    require(pa.size()==x.gas.size() && pa.size()==pb.size(),"Mechanical pressure observation size");
    for (std::size_t i=0;i<pa.size();++i)
        near(pa[i],pb[i],"Mechanical pressure history differs after batching");
    require(checkpoint==a.save_checkpoint("read-only-mechanical-observation"),
            "Mechanical diagnostics mutated committed state");
    for (std::size_t i=0;i<x.gas.size();++i) {
        near(x.gas[i].mass_kg,y.gas[i].mass_kg,"Batch changed gas mass");
        near(x.gas[i].energy_j,y.gas[i].energy_j,"Batch changed gas energy/RNG");
        near(x.gas[i].temperature_k,y.gas[i].temperature_k,"Batch changed gas temperature");
        near(a.gas_temperature_observation().mean_k()[i],b.gas_temperature_observation().mean_k()[i],"Batch skipped gas observations");
    }
    require(std::abs(y.thermal_residual_j)<1e-8 && std::abs(y.mass_residual_kg)<1e-12,"Batch broke balance");
    require(a.history().time_s == b.history().time_s && a.history().temperature_k == b.history().temperature_k,
            "Publication cadence changed history");
}
void fracture_retry() {
    Scenario s; auto& m=s.gas_model;
    m.split_transport=m.cuda_kawasaki_transport=m.cuda_batched_transport=true;
    m.cuda_network_transport=m.averaged_network_transport=m.coupled_gas_films=true;
    m.reference_temperature_k=300.; m.max_temperature_step_k=1.;
    s.settings.max_dt_s=.02; s.settings.minimum_dt_s=.005;
    CellConfig c; c.id="B"; c.dimensions_m={.02,.02,.02}; c.thermal_divisions={3,3,3};
    c.heat_capacity_j_per_k=100.; c.initial_temperature_k=400.;
    auto& r=c.conversion; r.enabled=true; r.mass_kg=.09; r.initial_precursor_fraction=.5;
    r.gas_compartment=0; r.degradation_rate_per_s=1e-30; r.degradation_activation_j_per_mol=0.;
    r.reaction_reference_k=400.; r.reaction_rate_per_s=.0007; r.reaction_activation_j_per_mol=0.;
    r.net_heat_j_per_kg=100000.; r.gas_yield=r.gas_yield_max=.1; s.cells={c};
    ShellConfig sh; sh.contents_id="B"; sh.material_id="test"; sh.thickness_m=.00015;
    sh.density_kg_m3=1600.; sh.specific_heat_j_kg_k=1000.; sh.contents_contact_h=1.; sh.seam_contact_h=1.;
    sh.surface_divisions={3,3,3}; add_physical_shell(s,sh);
    GasCompartment g; g.id="inside"; g.owner_cell=0; g.volume_m3=1e-6; g.initial_temperature_k=300.;
    g.initial_mass_kg=2e5*g.volume_m3/(287.*300.); s.gas_compartments={g};
    g.id="chamber"; g.owner_cell=-1; g.volume_m3=.001; g.initial_mass_kg=1e5*.001/(287.*300.);
    s.gas_compartments.push_back(g);
    GasChannel ch; ch.id="rupture"; ch.from=0; ch.to=1; ch.shell_object=6;
    ch.port_id="B:case:+z:outer"; ch.shell_thermal_volume=4; ch.rupture=true;
    ch.outside_pressure_pa=1e5; ch.opening_pressure_pa=50000.; ch.discharge_coefficient=1e-6;
    ch.opening.enabled=ch.opening.stochastic_front=ch.opening.whole_plate=true; ch.opening.area_rate_per_s=2.;
    ch.opening.fracture_energy_j_per_m2=300000.; s.gas_channels.clear(); for(int tile=0;tile<9;++tile){auto local=ch;local.id="rupture-"+std::to_string(tile);local.shell_thermal_volume=tile;s.gas_channels.push_back(local);}
    const auto mesh=build_thermal_mesh(s);
    CudaSolver reference(s,mesh), graph(s,mesh);
    reference.set_thermal_monte_carlo(true); graph.set_thermal_monte_carlo(true);
    reference.set_colored_kawasaki(true); graph.set_colored_kawasaki(true);
    RuntimeParameters runtime;
    const double dt=reference.step(0.,.02,.4,runtime);
    const auto batch=graph.advance_device_batch(0.,.02,1,.4,runtime,{});
    require(batch.error.empty() && batch.steps.size()==1,"GPU fracture retry failed");
    near(dt,batch.steps[0].dt_s,"GPU retry changed selected dt");
    // Unaffordable stochastic fragments are deferred as whole events; they
    // do not require the removed continuous-opening retry/floor collision.
    require(dt>=s.settings.minimum_dt_s-1e-12,"Fracture violated the physical step floor");
    require(graph.profile().split_step_retries==reference.profile().split_step_retries,
            "Host and device fracture retries differ");
    const auto a=reference.process_diagnostics(),b=graph.process_diagnostics();
    near(a.gas[0].energy_j,b.gas[0].energy_j,"GPU retry leaked discarded energy");
    near(a.channels[0].opening_fraction,b.channels[0].opening_fraction,"GPU retry changed aperture");
    near(a.fracture_work_j,b.fracture_work_j,"GPU retry lost fracture work");
    require(std::abs(b.thermal_residual_j)<1e-7 && std::abs(b.mass_residual_kg)<1e-13,"GPU fracture balance");
    std::cout<<"GPU fracture retries="<<graph.profile().split_step_retries<<" dt="<<dt<<'\n';
}
}
int main() { try {
    const auto s=fixture();
    Simulation reference(s); enable(reference); while(reference.step()) {}
    for (unsigned count : {1u,7u,64u}) {
        std::cout << "publication batch=" << count << '\n';
        Simulation graph(s); enable(graph); while(graph.advance_batch(count)) {}
        compare(reference,graph);
        require(graph.heating_protocol_states()[0].stopped,"GPU controller did not latch cutoff");
    }
    Simulation prefix(s); enable(prefix); prefix.advance_batch(3);
    auto checkpoint=prefix.save_checkpoint("device-batch");
    Simulation restored(s); restored.restore_checkpoint(checkpoint,"device-batch");
    while(prefix.advance_batch(7)) {}
    while(restored.advance_batch(64)) {}
    compare(prefix,restored);
    prefix.reset(); while(prefix.advance_batch(7)) {}
    // Reset retains solver selection; compare against a reset reference so
    // transport_changed UI events do not contaminate the physics comparison.
    reference.reset(); while(reference.step()) {} compare(reference,prefix);
    // Refuse a stiff solid step before ANY commit; a graph must not keep
    // evolving after failure merely because several steps were submitted.
    auto stiff=s; stiff.cells[0].conductivity_w_per_m_k={1e9,1e9,1e9};
    Simulation failed(stiff); enable(failed); bool caught=false;
    try { failed.advance_batch(64); } catch(const std::exception&) { caught=true; }
    require(caught && failed.step_count()==0 && failed.time_s()==0.,"Failed candidate advanced the batch");
    near(failed.cells()[0].temperature_k,300.,"Failed candidate modified committed state");
    Simulation explicit_reference(s), explicit_graph(s);
    explicit_reference.set_colored_kawasaki(true); explicit_graph.set_colored_kawasaki(true);
    while(explicit_reference.step()) {} while(explicit_graph.advance_batch(7)) {}
    compare(explicit_reference,explicit_graph);
    require(explicit_graph.profile().device_batch_steps==explicit_graph.step_count(),"Deterministic heat bypassed GPU control");
    fracture_retry();
    std::cout<<"GPU batch: 1/7/64-step publication, exact controller/events/observation cadence, restart/reset, balance and stop-before-commit passed\n";
} catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; } }
