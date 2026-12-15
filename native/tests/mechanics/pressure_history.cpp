#include "battery_native/simulation/simulation.hpp"
#include "battery_native/mechanics/shell_opening.hpp"
#include "battery_native/mechanics/pressure_history.hpp"
#include "battery_native/io/checkpoint_io.hpp"
#include <iostream>
#include <stdexcept>
using namespace battery;
void require(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }

// Same-build checkpoint fixture: represent a pressure jump with a cold load
// history. Gas inventories/energy stay untouched; this is not a heating model.
std::string load_history(const std::string& bytes, double pressure) {
    checkpoint::Reader r(bytes); checkpoint::Writer w;
    w.text(r.text());
    w.vector(r.vector<std::array<unsigned char,offsetof(ThermalState,internal_short_hazard)>>());
    w.vector(r.vector<InterfaceState>());
    w.vector(r.vector<GasState>());
    w.vector(r.vector<GasChannelState>());
    w.vector(r.vector<ShellDamageState>());
    w.vector(r.vector<std::array<unsigned char,offsetof(ElectricalState,polarization_current_a)>>());
    w.vector(r.vector<double>());
    w.text(r.text()); w.pod(r.pod<bool>());
    w.pod(r.pod<std::uint64_t>()); w.pod(r.pod<std::uint64_t>());
    auto history = r.vector<double>(); r.finish();
    for (auto& v : history) v = pressure;
    w.vector(history); return w.finish();
}
Scenario fixture(double tau) {
    Scenario s;
    s.gas_model.split_transport = true;
    s.gas_model.shell_pressure_average_s = tau;
    CellConfig c; c.id="B"; c.dimensions_m={.02,.02,.02};
    c.thermal_divisions={1,1,1}; c.heat_capacity_j_per_k=100.;
    c.initial_temperature_k=300.; s.cells={c};
    ShellConfig sh; sh.contents_id="B"; sh.material_id="test";
    sh.thickness_m=.00015; sh.density_kg_m3=1600.; sh.specific_heat_j_kg_k=1000.;
    sh.contents_contact_h=sh.seam_contact_h=1.; sh.surface_divisions={1,1,1};
    add_physical_shell(s,sh);
    GasCompartment g; g.id="inside"; g.owner_cell=0; g.volume_m3=1e-6;
    g.initial_temperature_k=300.; g.initial_mass_kg=200000.*g.volume_m3/(287.*300.);
    s.gas_compartments={g};
    GasChannel ch; ch.id="rupture"; ch.from=0; ch.to=-1; ch.shell_object=6;
    ch.port_id="B:case:+z:outer"; ch.shell_thermal_volume=0; ch.rupture=true;
    ch.outside_pressure_pa=100000.; ch.opening_pressure_pa=50000.;
    ch.discharge_coefficient=1e-20;
    ch.opening.enabled=ch.opening.stochastic_front=ch.opening.whole_plate=true;
    ch.opening.area_rate_per_s=20000.; s.gas_channels={ch}; return s;
}
double burst(double tau, double cap) {
    auto s=fixture(tau); auto mesh=build_thermal_mesh(s);
    CudaSolver a(s,mesh), resumed(s,mesh); RuntimeParameters runtime;
    a.restore_state(load_history(a.save_state(),100000.));
    double t=0.;
    for (int i=0;i<10000;++i) {
        const auto saved=a.save_state();
        a.prepare_step(t,cap,.4,runtime); a.discard_step();
        require(saved==a.save_state(),"Rejected step advanced pressure history");
        resumed.restore_state(saved);
        const double dt=a.step(t,cap,.4,runtime);
        require(resumed.step(t,cap,.4,runtime)==dt,"Restart changed dt");
        require(a.save_state()==resumed.save_state(),"Restart lost pressure memory");
        t+=dt;
        const auto d=a.process_diagnostics();
        require(std::abs(d.mass_residual_kg)<1e-13 && std::abs(d.thermal_residual_j)<1e-7,
                "Pressure filtering changed conservation");
        if(d.channels[0].opening_fraction>0.) return t;
    }
    throw std::runtime_error("Persistent pressure never ruptured shell");
}
int main() {
    try {
        for (double tau:{.1,1.,5.}) {
            const double exact=100000.+100000.*(1.-std::exp(-1./tau));
            double p=100000.;
            for(int i=0;i<1000;++i) p=advance_shell_pressure(p,200000.,.001,tau);
            require(std::abs(p-exact)<1e-7,"Average depends on timestep count");
            const double pulse=advance_shell_pressure(100000.,200000.,.005,tau);
            require(pulse-100000.<5000.,"One impulse bypasses time averaging");
            const double expected=tau*std::log(2.);
            for(double dt:{.01,.005}) {
                const double observed=burst(tau,dt);
                require(observed>=expected && observed<=expected+2.01*dt,
                        "Rupture threshold does not follow averaged pressure");
                std::cout<<"tau="<<tau<<" dt="<<dt<<" expected="<<expected<<" rupture="<<observed<<'\n';
            }
        }
        require(burst(0.,.01)<=.01,"Instantaneous diagnostic mode broken");
        std::cout<<"pressure history, rupture, retry, restart and ledgers PASS\n";
    } catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
