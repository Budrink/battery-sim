#include "battery_native/electrical/electrical_mesh.hpp"
#include "battery_native/simulation/simulation.hpp"
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
using namespace battery;
void require(bool ok,const char* why) { if(!ok) throw std::runtime_error(why); }
Scenario fixture(int nr,int nt,int nz,double current) {
    Scenario s;
    s.settings.duration_s=.1; s.settings.max_dt_s=.02;
    CellConfig c; c.id="HG2";c.shape=ShapeKind::Cylinder;c.dimensions_m={.0088,.0646};
    c.thermal_divisions={nr,nt,nz};c.heat_capacity_j_per_k=35.6;
    c.initial_temperature_k=298.15;c.conductivity_w_per_m_k={8,8,80};
    c.control_volumes=std::make_shared<geometry::ControlVolumes>(
        geometry::cylinder(.0088,.0646,nr,nt,nz));
    c.electrical.enabled=true;c.electrical.current_a=current;c.electrical.resistance_ohm=.02;
    s.cells.push_back(c);return s;
}
int main(int argc,char**) {
    try {
        for(int nr:{1,2,3}) for(int nz:{1,2,4}) {
            auto s=fixture(nr,16,nz,3.);
            const auto mesh=build_thermal_mesh(s);
            const auto e=build_electrical_mesh(s,mesh);
            std::vector<double> balance(mesh.volumes.size(),0.);
            double inlet=0,power=0;
            for(const auto& edge:e.edges) {
                const double dv=e.initial_potential[edge.a]-(edge.b<0?edge.terminal_potential:e.initial_potential[edge.b]);
                const double g=1./(.02*(edge.half_a+edge.half_b));
                balance[edge.a]+=dv*g;
                if(edge.b>=0)balance[edge.b]-=dv*g;
                else if(edge.terminal_potential==1)inlet-=dv*g;
                power+=dv*dv*g;
            }
            require(std::abs(inlet-50.)<1e-9,"Cylinder whole-cell resistance depends on mesh");
            require(std::abs(power-inlet)<1e-9,"Cylinder analytical electrical power balance");
            for(double b:balance)require(std::abs(b)<1e-9,"Cylinder axial potential violates KCL");
            if(argc>1)for(double sign:{-1.,1.}) {
                s.cells[0].electrical.current_a=sign*3.;
                Simulation sim(s);sim.run_to_end();
                const auto report=sim.electrical_states()[0];
                const double heat=9*.02*.1;
                require(report.error==0 && std::abs(report.resistance_ohm-.02)<1e-11,"CUDA cylinder electrical solve");
                require(std::abs(sim.joule_energy_j()-heat)<1e-10,"CUDA cylinder I^2R ledger");
                require(std::abs(sim.energy_balance_residual_j())<1e-8,"CUDA cylinder thermal ledger");
                for(const auto& state:sim.thermal_states())
                    require(std::abs(state.temperature_k-(298.15+heat/35.6))<1e-8,
                            "Unequal annular volumes must heat equally under uniform axial current");
            }
        }
        auto invalid=fixture(2,16,2,3.);invalid.cells[0].electrical.terminal_axis=0;
        bool rejected=false;
        try {build_electrical_mesh(invalid,build_thermal_mesh(invalid));}
        catch(const std::runtime_error&) {rejected=true;}
        require(rejected,"Unsupported radial terminals must not silently use Cartesian geometry");
        std::cout<<"cylindrical electrical geometry and conservation PASS\n";
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
