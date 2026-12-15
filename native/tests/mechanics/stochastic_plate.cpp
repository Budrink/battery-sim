#include "battery_native/simulation/simulation.hpp"
#include "battery_native/mechanics/opening_geometry.hpp"
#include <iostream>
#include <stdexcept>
using namespace battery;
bool cpu_backend=false;
bool implicit_backend=false;
bool mc_backend=false;
bool batched_backend=false;
void require(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
Scenario fixture(double cd=1e-20,double pressure=200000.,int divisions=3) {
    Scenario s;s.gas_model.split_transport=true;s.gas_model.reference_temperature_k=300.;
    s.gas_model.cpu_local_transport=cpu_backend;
    s.gas_model.cuda_kawasaki_transport=mc_backend;
    s.gas_model.cuda_batched_transport=batched_backend;
    s.gas_model.kawasaki_packet_fraction=.0078125;
    s.gas_model.implicit_local_transport=implicit_backend;
    s.gas_model.local_exchange_interval_s=.001;
    CellConfig c;c.id="B";c.dimensions_m={.02,.02,.02};c.thermal_divisions={divisions,divisions,divisions};
    c.heat_capacity_j_per_k=100.;c.initial_temperature_k=300.;s.cells={c};
    ShellConfig sh;sh.contents_id="B";sh.material_id="test";sh.thickness_m=.00015;
    sh.density_kg_m3=1600.;sh.specific_heat_j_kg_k=1000.;sh.contents_contact_h=1.;sh.seam_contact_h=1.;
    sh.surface_divisions={divisions,divisions,divisions};add_physical_shell(s,sh);
    GasCompartment g;g.id="inside";g.owner_cell=0;g.volume_m3=1e-6;g.initial_temperature_k=300.;
    g.initial_mass_kg=pressure*g.volume_m3/(287.*300.);s.gas_compartments={g};
    GasChannel ch;ch.id="rupture";ch.from=0;ch.to=-1;ch.shell_object=6;ch.port_id="B:case:+z:outer";
    ch.shell_thermal_volume=divisions*divisions/2;ch.rupture=true;ch.outside_pressure_pa=100000.;ch.opening_pressure_pa=50000.;
    ch.discharge_coefficient=cd;ch.opening.enabled=ch.opening.stochastic_front=ch.opening.whole_plate=true;ch.opening.area_rate_per_s=2.;
    if(mc_backend) {
        GasCompartment receiver;receiver.id="chamber";receiver.volume_m3=.001;
        receiver.initial_temperature_k=300;receiver.initial_mass_kg=1e5*.001/(287*300);
        s.gas_compartments.push_back(receiver);ch.to=1;
    }
    s.gas_channels={ch};return s;
}

#include "stochastic_plate_checks.hpp"
int main(){try {stochastic_plate_regression();return 0;} catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}
