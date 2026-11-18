#include "battery_native/geometry/control_volume_geometry.hpp"
#include "battery_native/mechanics/shell_opening.hpp"
#include "battery_native/simulation/cuda_solver.hpp"
#include "battery_native/simulation/simulation.hpp"
#include "battery_native/io/checkpoint_io.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace battery;
namespace {
void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
std::vector<ShellDamageState> all_shell_states(const CudaSolver& solver) {
    // Public coarse observations intentionally omit fine mechanical clocks.
    // The same-build checkpoint contains them; do not add a hot-path readback.
    const auto bytes=solver.save_state(); checkpoint::Reader reader(bytes);
    require(reader.text()=="cuda-state-v6","Update test checkpoint layout");
    reader.vector<std::array<unsigned char,offsetof(ThermalState,internal_short_hazard)>>(); reader.vector<InterfaceState>();
    reader.vector<GasState>(); reader.vector<GasChannelState>();
    return reader.vector<ShellDamageState>();
}
Scenario fixture(double rate) {
    Scenario s;
    CellConfig c; c.id="cylinder"; c.shape=ShapeKind::Cylinder;
    // Geometry used by the current FSRI30 contract, before adding the casing.
    c.dimensions_m={.008796891749922806,.06464}; c.thermal_divisions={3,16,2};
    c.heat_capacity_j_per_k=60.; c.initial_temperature_k=300.; s.cells={c};
    ShellConfig sh; sh.contents_id=c.id; sh.material_id="steel";
    sh.thickness_m=.0002; sh.density_kg_m3=7800.; sh.specific_heat_j_kg_k=500.;
    sh.contents_contact_h=500.; sh.seam_contact_h=1000.; add_physical_shell(s,sh);
    auto& m=s.gas_model;
    m.split_transport=m.cuda_kawasaki_transport=m.cuda_batched_transport=true;
    m.cuda_network_transport=m.averaged_network_transport=m.coupled_gas_films=true;
    m.shell_pressure_average_s=0.;
    s.settings.max_dt_s=.05; s.settings.minimum_dt_s=.005;
    GasCompartment g; g.id="inside"; g.owner_cell=0; g.volume_m3=1e-6;
    g.initial_temperature_k=300.; g.initial_mass_kg=135000.*g.volume_m3/(287.*300.);
    s.gas_compartments.push_back(g);
    g.id="chamber"; g.owner_cell=-1; g.volume_m3=.001;
    g.initial_mass_kg=1e5*g.volume_m3/(287.*300.); s.gas_compartments.push_back(g);
    for(const auto& f:s.cells[6].control_volumes->faces) if(f.b<0 && f.boundary=="+z") {
        GasChannel ch; ch.id="cap-"+std::to_string(f.a); ch.from=0; ch.to=1;
        ch.shell_object=6; ch.shell_thermal_volume=f.a; ch.port_id="cylinder:case:+z:outer";
        ch.rupture=true; ch.opening_pressure_pa=50000.; ch.discharge_coefficient=1e-20;
        auto& o=ch.opening; o.enabled=o.deterministic_aperture=o.whole_plate=o.stochastic_front=true;
        o.area_rate_per_s=rate; o.fracture_energy_j_per_m2=500.;
        o.valve_radius_m=.001; o.valve_pressure_factor=.5; o.neighbor_weakening=0.;
        s.gas_channels.push_back(ch);
    }
    return s;
}
void compare(const CudaSolver& host, const CudaSolver& batch) {
    const auto a=host.process_diagnostics(),b=batch.process_diagnostics();
    require(a.fracture_pixels.size()==b.fracture_pixels.size(),"Pixel count differs");
    for(std::size_t i=0;i<a.fracture_pixels.size();++i)
        require(a.fracture_pixels[i].opening_fraction==b.fracture_pixels[i].opening_fraction,
                "Host/batch pixel state differs");
    require(std::abs(a.fracture_work_j-b.fracture_work_j)<1e-12,"Fracture work differs");
    for(const auto* d:{&a,&b})
        require(std::abs(d->thermal_residual_j)<1e-7 && std::abs(d->mass_residual_kg)<1e-13,
                "Fracture scheduling violates balance");
    require(host.profile().fracture_gas_passes==batch.profile().fracture_gas_passes,
            "Host/batch schedule differs");
}
void run(double rate, bool waiting) {
    const auto s=fixture(rate);
    const auto mesh=build_thermal_mesh(s); CudaSolver host(s,mesh),batch(s,mesh),rollback(s,mesh);
    for(auto* sim:{&host,&batch,&rollback}){sim->set_thermal_monte_carlo(true);sim->set_colored_kawasaki(true);}
    RuntimeParameters rt;
    const auto saved=rollback.save_state(); rollback.prepare_step(0,.05,.4,rt); rollback.discard_step();
    require(rollback.save_state()==saved,"Lookahead advanced clocks on a rejected step");
    const double dt=host.step(0,.05,.4,rt);
    const auto b=batch.advance_device_batch(0,.05,1,.4,rt,{});
    require(b.error.empty() && b.steps.size()==1 && std::abs(dt-b.steps[0].dt_s)<1e-12,"Batch failed/dt differs");
    compare(host,batch);
    if(waiting) {
        require(host.profile().fracture_gas_passes==1,"Waiting clocks cause global gas substeps");
        const auto ha=all_shell_states(host),hb=all_shell_states(batch);
        bool accumulated=false;
        for(std::size_t i=0;i<ha.size();++i) {
            require(std::abs(ha[i].failure_hazard-hb[i].failure_hazard)<1e-12,"Hazards differ");
            accumulated|=ha[i].failure_hazard>0.;
        }
        require(accumulated,"Waiting clocks were frozen");
        for(const auto& ch:batch.process_diagnostics().channels)
            require(ch.opening_fraction==0.,"Waiting clock invented a rupture");
    } else {
        require(host.profile().fracture_gas_passes>1,"Actual event lost pressure feedback");
        double area=0.;for(const auto& ch:host.process_diagnostics().channels)area+=ch.effective_area_m2;
        require(std::abs(area/(std::acos(-1.)*1e-6)-1.)<1e-9,"Valve did not fully open");
        const auto passes=host.profile().fracture_gas_passes;
        host.step(dt,.05,.4,rt);const auto held=batch.advance_device_batch(dt,dt+.05,1,.4,rt,{});
        require(held.error.empty() && held.steps.size()==1,"Exhausted valve batch failed");
        compare(host,batch);
        require(host.profile().fracture_gas_passes-passes==1,
                "Obsolete coarse thermal clock subcycles an exhausted pixel valve");
    }
    std::cout<<(waiting?"waiting hazard":"exhausted valve")<<": single gas pass; actual rupture/rollback/batch/ledger checks pass\n";
}
}
int main(){try {run(1e-12,true);run(2000.,false);}
catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
