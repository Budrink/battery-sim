#include "battery_native/mechanics/fracture_mesh.hpp"
#include "battery_native/geometry/control_volume_geometry.hpp"
#include "battery_native/mechanics/pixel_rupture.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

namespace battery {
FractureMesh build_fracture_mesh(const Scenario& s, const ThermalMesh& thermal) {
    FractureMesh result;
    std::map<std::string, std::vector<int>> groups;
    std::map<int, std::map<int,int>> channel_at;
    for (int i = 0; i < int(s.gas_channels.size()); ++i) {
        const auto& c = s.gas_channels[i];
        if (c.shell_object < 0 || !c.opening.whole_plate || !c.opening.deterministic_aperture) continue;
        const auto& shell = s.cells[c.shell_object];
        if (!shell.fracture_volumes) continue;
        if (!channel_at[c.shell_object].emplace(c.shell_thermal_volume,i).second)
            throw std::runtime_error("Multiple rupture channels on one coarse shell face");
    }
    for (const auto& [object, channels] : channel_at) {
        const auto& shell = s.cells[object];
        if (channels.size() != shell.control_volumes->volumes.size())
            throw std::runtime_error("Fracture pixels require complete coarse shell coverage");
        const auto key = shell.id.back() == 'z' ? shell.id : shell.shell_contents_id + ":barrel";
        groups[key].push_back(object);
    }
    for (const auto& [key, objects] : groups) {
        std::map<std::pair<int,int>,int> pixel_at;
        std::vector<std::pair<int, geometry::Face>> boundaries;
        for (int object : objects) {
            const auto& shell = s.cells[object];
            const auto label = shell.id.substr(shell.id.size()-2);
            for (const auto& face : shell.fracture_volumes->faces) {
                if (face.b >= 0 || face.boundary != label) continue;
                const int id = result.pixels.size();
                FracturePixel pixel;
                pixel.object = object; pixel.local = face.a; pixel.area = face.area_m2;
                double sum = 0., largest = 0.;
                for (auto coarse : shell.control_volumes->faces) {
                    if (coarse.b >= 0 || coarse.boundary != label) continue;
                    coarse.normal = {-coarse.normal.x,-coarse.normal.y,-coarse.normal.z};
                    const double area = geometry::cylindrical_face_overlap(face,shell.position_m,coarse,shell.position_m);
                    if (area <= 1e-18) continue;
                    const int channel = channel_at.at(object).at(coarse.a);
                    result.bindings.push_back({id,thermal.object_offsets[object]+coarse.a,channel,area});
                    sum += area;
                    if (area > largest) { largest = area; pixel.channel = channel; }
                }
                if (std::abs(sum/pixel.area-1.) > 1e-9)
                    throw std::runtime_error("Fracture pixel loses coarse-face area");
                const auto& law = s.gas_channels[pixel.channel].opening;
                if (law.seam_width_m > 0.)
                    throw std::runtime_error("Curved seam needs an explicit mask");
                if (law.valve_radius_m > 0.) {
                    if (!face.cartesian_cap || law.valve_u_m != 0. || law.valve_v_m != 0.)
                        throw std::runtime_error("Pixel valve must be centred on a cap");
                    pixel.weak_fraction = geometry::disk_rectangle_area(law.valve_radius_m,face.rectangle)/pixel.area;
                    pixel.weak_factor = law.valve_pressure_factor;
                }
                pixel.key = pixel_mix(law.rupture_seed ^ pixel_channel_key(shell.id) ^ pixel_mix(face.a));
                pixel_at[{object,face.a}] = id;
                result.pixels.push_back(pixel);
            }
        }
        const auto attach = [&](int a,int b) {
            auto& p = result.pixels[a];
            for (int n : p.neighbors) if (n == b) return;
            for (int& n : p.neighbors) if (n < 0) { n = b; return; }
            throw std::runtime_error("Fracture pixel has more than four edge neighbours");
        };
        for (int object : objects) {
            const auto& shell = s.cells[object];
            for (const auto& f : shell.fracture_volumes->faces) {
                if (f.b >= 0) {
                    const int a = pixel_at.at({object,f.a}), b = pixel_at.at({object,f.b});
                    attach(a,b); attach(b,a);
                } else if (f.boundary == "angle_begin" || f.boundary == "angle_end")
                    boundaries.emplace_back(object,f);
            }
        }
        // Material quadrant boundaries do not interrupt the mechanical barrel.
        for (std::size_t i=0; i<boundaries.size(); ++i)
            for (std::size_t j=i+1; j<boundaries.size(); ++j) {
                const auto& [a,fa]=boundaries[i]; const auto& [b,fb]=boundaries[j];
                if (a==b) continue;
                if (geometry::cylindrical_face_overlap(fa,s.cells[a].position_m,fb,s.cells[b].position_m)>1e-18) {
                    attach(pixel_at.at({a,fa.a}),pixel_at.at({b,fb.a}));
                    attach(pixel_at.at({b,fb.a}),pixel_at.at({a,fa.a}));
                }
            }
        result.groups.push_back(result.pixels.size());
    }
    std::vector<double> areas(s.gas_channels.size());
    for (const auto& b : result.bindings) areas[b.channel] += b.area;
    for (const auto& [object, channels] : channel_at)
        for (const auto& [local,channel] : channels)
            if (std::abs(areas[channel]/gas_channel_area(s,s.gas_channels[channel])-1.)>1e-9)
                throw std::runtime_error("Fracture remapping loses gas channel area");
    return result;
}
}
