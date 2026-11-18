#include "battery_native/geometry/control_volume_geometry.hpp"
#include "battery_native/thermal/thermal_mesh.hpp"
#include "battery_native/simulation/cuda_solver.hpp"
#include "battery_native/simulation/simulation.hpp"
#include "battery_native/mechanics/fracture_mesh.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace battery;
void require(bool x, const char* message) {
    if (!x)
        throw std::runtime_error(message);
}
int main(int argc, char**) {
    try {
        constexpr double pi = 3.14159265358979323846, r = .009, h = .065;
        for(int across:{7,11,17}) {
            const auto cap=geometry::pixel_disk(r,.0002,across);
            const auto core=geometry::cylinder(r,h,3,16,2,0,-pi/4,7*pi/4);
            double volume=0,area=0,rim=0,valve=0;int central=0;
            const double pitch=2*r/across;
            for(const auto& v:cap.volumes) {
                volume+=v.measure_m3;
                require(std::hypot(v.center.x,v.center.y)<r,"Cut pixel centroid lies outside disk");
                if(std::abs(v.center.x)<1e-12 && std::abs(v.center.y)<1e-12)++central;
                require(std::abs((v.bounds_high.x-v.bounds_low.x)/pitch-1)<1e-12 &&
                        std::abs((v.bounds_high.y-v.bounds_low.y)/pitch-1)<1e-12,"Cap pixel is not square");
            }
            require(central==1,"Disk has no unique, finite central pixel");
            for(const auto& f:cap.faces) if(f.b<0) {
                if(f.boundary=="+z") {
                    area+=f.area_m2;
                    valve+=geometry::disk_rectangle_area(.001,f.rectangle);
                    double contact=0;
                    for(const auto& cf:core.faces) if(cf.b<0 && cf.boundary=="-z")
                        contact+=geometry::cylindrical_face_overlap(f,{0,0,-h/2-.0001},cf,{});
                    require(std::abs(contact/f.area_m2-1)<1e-9,"Square pixel loses contact with radial contents");
                } else if(f.material_axis==0)rim+=f.area_m2;
            }
            require(std::abs(volume/(pi*r*r*.0002)-1)<1e-12,"Pixel disk volume not conserved");
            require(std::abs(area/(pi*r*r)-1)<1e-12,"Pixel disk area not conserved");
            require(std::abs(rim/(2*pi*r*.0002)-1)<1e-12,"Pixel disk perimeter contact not conserved");
            require(std::abs(valve/(pi*.001*.001)-1)<1e-12,"Central valve area lost in Cartesian pixels");
        }
        for (int angular : {8, 16, 32}) {
            auto grid = geometry::cylinder(r, h, 3, angular, 4);
            double volume = 0, top = 0, side = 0;
            for (const auto& v : grid.volumes)
                volume += v.measure_m3;
            for (const auto& f : grid.faces)
                if (f.b < 0) {
                    if (f.boundary == "outer")
                        side += f.area_m2;
                    if (f.boundary == "+z")
                        top += f.area_m2;
                }
            require(std::abs(volume / (pi * r * r * h) - 1) < 1e-13,
                    "Cylinder volume changes with resolution");
            require(std::abs(top / (pi * r * r) - 1) < 1e-13, "Wrong cap area");
            require(std::abs(side / (2 * pi * r * h) - 1) < 1e-13, "Wrong cylindrical wall area");
            for (int z = 0; z < 4; ++z)
                for (int ring = 0; ring < 3; ++ring) {
                    const int a = ring + 3 * (angular - 1 + angular * z), b = ring + 3 * angular * z;
                    int periodic = 0;
                    for (const auto& f : grid.faces)
                        periodic += (f.a == a && f.b == b);
                    require(periodic == 1, "Missing or duplicate periodic angular face");
                }
        }
        auto cube = geometry::box({.02, .03, .04}, {2, 3, 4});
        double volume = 0;
        for (const auto& v : cube.volumes)
            volume += v.measure_m3;
        require(std::abs(volume / .000024 - 1) < 1e-14, "Box generator changed volume");
        // Steady radial conduction through an annulus has an exact resistance:
        // ln(ro/ri)/(2*pi*k*h). Sum the finite-volume resistances in one sector,
        // including both boundary half-cells, and put all sectors in parallel.
        double previous = 1.;
        for (int radial : {8, 16, 32}) {
            const auto annulus = geometry::cylinder(.02, .04, radial, 16, 1, .01);
            double resistance = 0.;
            for (const auto& f : annulus.faces)
                if (f.material_axis == 0 && f.a < radial)
                    resistance += (f.distance_a_m + (f.b >= 0 ? f.distance_b_m : 0.)) / (3. * f.area_m2);
            resistance /= 16.;
            const double exact = std::log(2.) / (2 * pi * 3. * .04);
            const double error = std::abs(resistance / exact - 1.);
            require(error < previous * .3, "Radial conduction is not second-order convergent");
            previous = error;
        }
        require(previous < .0002, "Cylindrical conductance differs from analytical annulus");
        Scenario s;
        CellConfig c;
        c.id = "cylinder";
        c.shape = ShapeKind::Cylinder;
        c.dimensions_m = {r, h};
        c.thermal_divisions = {2, 8, 2};
        c.heat_capacity_j_per_k = 60;
        c.initial_temperature_k = 300;
        c.control_volumes = std::make_shared<geometry::ControlVolumes>(geometry::cylinder(r, h, 2, 8, 2));
        c.initial_temperature_field_k.resize(32);
        for (int i = 0; i < 32; ++i)
            c.initial_temperature_field_k[i] = 300 + (i % 2) * 20;
        s.cells = {c};
        auto mesh = build_thermal_mesh(s);
        double capacity = 0;
        for (const auto& v : mesh.volumes) {
            capacity += v.capacity_j_per_k;
            require(v.physical_volume_m3 > 0, "Missing volume measure");
        }
        require(std::abs(capacity - 60) < 1e-12, "Mesh changed macro heat capacity");
        if (argc > 1) {
            CudaSolver solver(s, mesh);
            RuntimeParameters runtime;
            double t = 0;
            for (int i = 0; i < 100; ++i)
                t += solver.step(t, .001, .2, runtime);
            std::vector<ThermalState> state;
            solver.download_field(state);
            double energy = 0, initial = 0;
            for (std::size_t i = 0; i < state.size(); ++i) {
                energy += state[i].stored_energy_j;
                initial += mesh.volumes[i].capacity_j_per_k * mesh.volumes[i].initial_temperature_k;
                require(state[i].temperature_k >= 300 - 1e-10 && state[i].temperature_k <= 320 + 1e-10,
                        "Heat violates maximum principle");
            }
            require(std::abs(energy - initial) < 1e-8, "Curved-volume heat does not conserve energy");
        }
        Scenario closed;
        auto contents = c;
        contents.thermal_divisions = {2, 16, 2};
        contents.initial_temperature_field_k.clear();
        contents.control_volumes.reset();
        closed.cells = {contents};
        ShellConfig casing;
        casing.contents_id = contents.id;
        casing.material_id = "steel";
        casing.thickness_m = .0002;
        casing.density_kg_m3 = 7800;
        casing.specific_heat_j_kg_k = 500;
        casing.contents_contact_h = 500;
        casing.seam_contact_h = 1000;
        add_physical_shell(closed, casing);
        auto shell_mesh = build_thermal_mesh(closed);
        double shell_capacity = 0;
        for (std::size_t i = 1; i < closed.cells.size(); ++i)
            shell_capacity += closed.cells[i].heat_capacity_j_per_k;
        const double shell_volume = pi * (r + .0002) * (r + .0002) * (h + .0004) - pi * r * r * h;
        require(std::abs(shell_capacity / (shell_volume * 7800 * 500) - 1) < 1e-12,
                "Curved shell loses/duplicates corner mass");
        require(closed.interfaces.size() == 18, "Missing core/shell/seam connections");
        // Two angular tiles per quadrant are valid non-periodic annular sectors.
        // Coarsening must not polygonise the cylinder or change casing inventory.
        Scenario coarse;
        contents.thermal_divisions = {2, 8, 2};
        coarse.cells = {contents};
        add_physical_shell(coarse, casing);
        const auto coarse_mesh = build_thermal_mesh(coarse);
        require(coarse_mesh.object_offsets[1]*2==shell_mesh.object_offsets[1],
                "Contents coarsening did not change only the contents grid");
        require(coarse_mesh.volumes.size()*2==shell_mesh.volumes.size(),
                "Thermal shell no longer follows the original thermal grid");
        require(coarse.cells[6].fracture_volumes->volumes.size()==closed.cells[6].fracture_volumes->volumes.size(),
                "Thermal resolution changed independent cap fracture pixels");
        auto no_pixels=closed;
        for(auto& cell:no_pixels.cells)cell.fracture_volumes.reset();
        const auto same_heat=build_thermal_mesh(no_pixels);
        require(same_heat.volumes.size()==shell_mesh.volumes.size() && same_heat.links.size()==shell_mesh.links.size(),
                "Fracture pixels allocated extra thermal graph nodes or edges");
        for (std::size_t i = 0; i < closed.cells.size(); ++i)
            require(std::abs(coarse.cells[i].heat_capacity_j_per_k / closed.cells[i].heat_capacity_j_per_k - 1.) < 1e-12,
                    "Angular coarsening changes heat capacity");
        for (std::size_t i = 0; i < closed.ports.size(); ++i)
            require(std::abs(coarse.ports[i].area_m2 / closed.ports[i].area_m2 - 1.) < 1e-12,
                    "Angular coarsening changes physical port area");
        for (std::size_t i = 0; i < coarse.interfaces.size(); ++i) {
            double sum = 0.;
            for (int j = coarse_mesh.interface_offsets[i]; j < coarse_mesh.interface_offsets[i + 1]; ++j)
                sum += coarse_mesh.links[coarse_mesh.interface_links[j]].weight;
            require(std::abs(sum - 1.) < 1e-12, "Coarse curved contact loses area");
        }
        auto partial = coarse;
        GasCompartment air;
        air.id = "air";
        air.volume_m3 = .001;
        air.initial_mass_kg = .001;
        air.initial_temperature_k = 300.;
        partial.gas_compartments.push_back(air);
        GasContact contact;
        contact.compartment = 0;
        contact.port_id = "cylinder:case:+z:outer";
        contact.h_w_per_m2_k = 50.;
        partial.gas_contacts = {contact};
        const auto whole_contact = build_thermal_mesh(partial);
        partial.gas_contacts[0].surface_fraction = .25;
        contact.surface_fraction = .75;
        partial.gas_contacts.push_back(contact);
        const auto split_contact = build_thermal_mesh(partial);
        double whole_area = 0., split_area = 0., whole_g = 0., split_g = 0.;
        for (const auto& p : whole_contact.gas_patches) { whole_area += p.surface_area_m2; whole_g += p.conductance_w_per_k; }
        for (const auto& p : split_contact.gas_patches) { split_area += p.surface_area_m2; split_g += p.conductance_w_per_k; }
        require(std::abs(whole_area / split_area - 1.) < 1e-12 && std::abs(whole_g / split_g - 1.) < 1e-12,
                "Surface overlap must scale both collision area and heat conductance");
        partial.gas_contacts[0].surface_fraction = 1.1;
        bool invalid_fraction = false;
        try { build_thermal_mesh(partial); } catch (const std::runtime_error&) { invalid_fraction = true; }
        require(invalid_fraction, "Invalid geometric overlap accepted");
        for (std::size_t i = 0; i < closed.interfaces.size(); ++i) {
            double sum = 0;
            for (int j = shell_mesh.interface_offsets[i]; j < shell_mesh.interface_offsets[i + 1]; ++j)
                sum += shell_mesh.links[shell_mesh.interface_links[j]].weight;
            require(std::abs(sum - 1) < 1e-12, "Curved contact loses area");
        }
        if (argc > 1) {
            closed.gas_model.split_transport = true;
            closed.gas_model.cuda_kawasaki_transport = true;
            closed.gas_model.cuda_batched_transport = true;
            closed.gas_model.cuda_network_transport = true;
            closed.gas_model.coupled_gas_films = true;
            closed.settings.max_dt_s = .05;
            closed.settings.minimum_dt_s = .005;
            GasCompartment inside;
            inside.id = "inside";
            inside.owner_cell = 0;
            inside.volume_m3 = 1e-6;
            inside.initial_temperature_k = 300.;
            inside.initial_mass_kg = 2e5 * inside.volume_m3 / (287. * 300.);
            auto outside = inside;
            outside.id = "chamber";
            outside.owner_cell = -1;
            outside.volume_m3 = .001;
            outside.initial_mass_kg = 1e5 * outside.volume_m3 / (287. * 300.);
            closed.gas_compartments = {inside, outside};
            const int cap = 6;
            for (const auto& f : closed.cells[cap].control_volumes->faces)
                if (f.b < 0 && f.boundary == "+z") {
                    GasChannel ch;
                    ch.id = "cap-" + std::to_string(f.a);
                    ch.from = 0;
                    ch.to = 1;
                    ch.shell_object = cap;
                    ch.shell_thermal_volume = f.a;
                    ch.port_id = "cylinder:case:+z:outer";
                    ch.rupture = true;
                    ch.opening_pressure_pa = 50000.;
                    ch.discharge_coefficient = .7;
                    ch.opening.enabled = ch.opening.deterministic_aperture = ch.opening.whole_plate =
                        ch.opening.stochastic_front = true;
                    ch.opening.area_rate_per_s = 20.;
                    ch.opening.fracture_energy_j_per_m2 = 500.;
                    ch.opening.valve_radius_m = .001;
                    ch.opening.valve_pressure_factor = .5;
                    closed.gas_channels.push_back(ch);
                }
            const auto mesh = build_thermal_mesh(closed);
            const auto fracture=build_fracture_mesh(closed,mesh);
            require(fracture.pixels.size()==45,"Expected independent 7x7 clipped cap pixels");
            CudaSolver solver(closed, mesh);
            RuntimeParameters runtime;
            const auto saved = solver.save_state();
            const double dt = solver.prepare_step(0, .05, .4, runtime);
            solver.discard_step();
            require(saved == solver.save_state(), "Curved fracture candidate leaked state");
            require(dt == solver.step(0, .05, .4, runtime), "Curved fracture retry is not reproducible");
            const auto d = solver.process_diagnostics();
            double area = 0.;
            int open = 0;
            for (std::size_t i = 0; i < d.channels.size(); ++i) {
                area += d.channels[i].effective_area_m2;
                open += d.channels[i].opening_fraction > 0;
            }
            require(area > 0 && area < .5 * pi * r * r, "Curved cap tore fully before pressure unloading");
            require(open > 1, "Curved fracture did not use independent square pixels");
            require(d.fracture_work_j > 0 && std::abs(d.thermal_residual_j) < 1e-7 &&
                        std::abs(d.mass_residual_kg) < 1e-13,
                    "Curved fracture violates thermodynamic ledger");
            std::cout << "curved CUDA rupture: " << open << " coarse channels, area=" << area
                      << " m2, work=" << d.fracture_work_j << " J\n";
            // Only the small centred valve is above threshold. The central
            // square must open, spend fracture energy, and expose a gas path;
            // every non-valve pixel must remain closed.
            auto centered=closed;
            centered.gas_compartments[0].initial_mass_kg=135000.*inside.volume_m3/(287.*300.);
            centered.gas_model.shell_pressure_average_s=0.;
            int central=-1;
            for(std::size_t i=0;i<centered.cells[cap].fracture_volumes->volumes.size();++i) {
                const auto& p=centered.cells[cap].fracture_volumes->volumes[i].center;
                if(std::hypot(p.x,p.y)<1e-12)central=int(i);
            }
            require(central>=0,"Central rupture pixel missing");
            for(auto& ch:centered.gas_channels) {
                ch.discharge_coefficient=1e-20;ch.opening.area_rate_per_s=2000.;
                ch.opening.neighbor_weakening=0.;
            }
            const auto cm=build_thermal_mesh(centered);CudaSolver cs(centered,cm);
            cs.step(0,.05,.4,runtime);
            const auto cd=cs.process_diagnostics();
            double central_area=0;
            for(const auto& pixel:cd.fracture_pixels)
                if(pixel.local==central)require(pixel.opening_fraction>0.,"Central square stayed closed");
                else require(pixel.opening_fraction==0.,"Subthreshold non-valve square opened");
            for(const auto& channel:cd.channels)central_area+=channel.effective_area_m2;
            require(central_area>0.,"Central pixel is mechanically unbreakable or has no gas passage");
            require(std::abs(cd.fracture_work_j-500.*central_area)<1e-10 &&
                    std::abs(cd.thermal_residual_j)<1e-7,"Central pixel fracture work is not conserved");
            std::cout<<"central square opened area="<<central_area<<" m2; surrounding squares remain closed\n";
            require(std::abs(central_area/(pi*.001*.001)-1.)<1e-9,"Central pixel lost valve area across coarse sectors");
            const auto restart=cs.save_state();
            cs.step(.05,.05,.4,runtime);const auto continuation=cs.save_state();
            cs.restore_state(restart);cs.step(.05,.05,.4,runtime);
            require(cs.save_state()==continuation,"Checkpoint lost independent pixel state/RNG clocks");
            auto batched_scene=centered;
            batched_scene.gas_model.averaged_network_transport=true;
            CudaSolver host_pixels(batched_scene,cm), batch_pixels(batched_scene,cm);
            for(auto* sim:{&host_pixels,&batch_pixels}) {
                sim->set_thermal_monte_carlo(true);sim->set_colored_kawasaki(true);
            }
            const double host_dt=host_pixels.step(0,.05,.4,runtime);
            const auto gpu_batch=batch_pixels.advance_device_batch(0,.05,1,.4,runtime,{});
            require(gpu_batch.error.empty() && gpu_batch.steps.size()==1,"Pixel GPU batch failed");
            require(std::abs(host_dt-gpu_batch.steps[0].dt_s)<1e-12,"Pixel batch changed timestep");
            const auto hp=host_pixels.process_diagnostics(),bp=batch_pixels.process_diagnostics();
            require(hp.fracture_pixels.size()==bp.fracture_pixels.size(),"Batch lost pixel observations");
            for(std::size_t i=0;i<hp.fracture_pixels.size();++i)
                require(hp.fracture_pixels[i].opening_fraction==bp.fracture_pixels[i].opening_fraction,
                        "Batch commit changed pixel RNG/opening");
            require(std::abs(hp.fracture_work_j-bp.fracture_work_j)<1e-12 &&
                    std::abs(bp.thermal_residual_j)<1e-7,"Pixel batch lost fracture energy");
            // A crack crosses the artificial material-sector seam of the barrel.
            // Caps are separate plates; the four lateral material objects are not.
            closed.gas_channels.clear();
            closed.gas_compartments[0].initial_mass_kg = 140000. * inside.volume_m3 / (287. * 300.);
            for (int object = 1; object <= 4; ++object)
                for (const auto& f : closed.cells[object].control_volumes->faces)
                    if (f.b < 0 &&
                        f.boundary == closed.cells[object].id.substr(closed.cells[object].id.size() - 2)) {
                        GasChannel ch;
                        ch.id = "barrel-" + std::to_string(object) + "-" + std::to_string(f.a);
                        ch.from = 0;
                        ch.to = 1;
                        ch.shell_object = object;
                        ch.shell_thermal_volume = f.a;
                        ch.port_id = closed.cells[object].id + ":outer";
                        ch.rupture = true;
                        ch.opening_pressure_pa = 50000.;
                        ch.discharge_coefficient = 1e-20;
                        ch.opening.enabled = ch.opening.deterministic_aperture = ch.opening.whole_plate =
                            ch.opening.stochastic_front = true;
                        ch.opening.area_rate_per_s = 20.;
                        ch.opening.neighbor_weakening = .5;
                        if (object == 1 && f.a == 3)
                            ch.opening.initial_mechanical_damage = 1.;
                        closed.gas_channels.push_back(ch);
                    }
            const auto barrel_mesh = build_thermal_mesh(closed);
            CudaSolver barrel(closed, barrel_mesh);
            barrel.step(0, .05, .4, runtime);
            const auto bd = barrel.process_diagnostics();
            bool crossed = false;
            for (std::size_t i = 0; i < closed.gas_channels.size(); ++i)
                if (closed.gas_channels[i].shell_object == 2 &&
                    closed.gas_channels[i].shell_thermal_volume == 0)
                    crossed = bd.channels[i].opening_fraction > 0.;
            require(crossed, "Artificial barrel material seam blocks crack weakening");
        }
        std::cout
            << "control volumes: exact cylinder measures, periodic topology, capacity and contacts PASS\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
