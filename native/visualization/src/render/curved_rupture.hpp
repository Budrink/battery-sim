#pragma once
#include "battery_native/geometry/control_volume_geometry.hpp"
#include "rupture_ink.hpp"

namespace battery {
// Display only. The accepted aperture fractions come from mechanics; sampling
// a disk/arc chart must never change their hydraulic area or fracture work.
template <class Vertex, class Frame>
void append_curved_rupture(const Scenario& scene, const Frame& frame, int object, float offset,
                           const std::vector<std::size_t>& open_channels,
                           const std::vector<std::size_t>& open_pixels,
                           std::vector<Vertex>& vertices, std::vector<unsigned>& indices) {
    const auto& shell = scene.cells[object];
    const bool cap = shell.id.back() == 'z';
    std::vector<const geometry::Face*> faces;
    const bool pixel_field = shell.fracture_volumes && !open_pixels.empty();
    const auto& geometry = pixel_field ? shell.fracture_volumes : shell.control_volumes;
    for (const auto& f : geometry->faces)
        if (f.b < 0 && f.boundary == shell.id.substr(shell.id.size() - 2))
            faces.push_back(&f);
    if (faces.empty())
        return;
    const float radius = std::hypot(faces.front()->center.x, faces.front()->center.y);
    const float middle = (faces.front()->chart[2] + faces.back()->chart[3]) * .5;
    const auto uv = [&](const geometry::Face& f) {
        return cap ? glm::vec2(f.center.x, f.center.y)
                   : glm::vec2(radius * ((f.chart[2] + f.chart[3]) * .5 - middle), f.center.z);
    };
    glm::vec2 dimensions{};
    std::vector<rupture_ink::Site> sites;
    for (const auto* f : faces) {
        dimensions = glm::max(dimensions, glm::abs(uv(*f)) * 2.f);
        const auto add_site = [&](float fraction) {
            fraction = std::clamp(fraction, 0.f, 1.f);
            if (fraction <= 0.f)
                return;
            // Equal-area seed, not a stretched bounding box: a long thermal
            // tile no longer paints a longitudinal stripe at first rupture.
            const float half = .5f * std::sqrt(float(f->area_m2));
            const auto centre=f->cartesian_cap
                ? glm::vec2((f->rectangle[0]+f->rectangle[1])/2,(f->rectangle[2]+f->rectangle[3])/2):uv(*f);
            const auto size=f->cartesian_cap
                ? glm::vec2((f->rectangle[1]-f->rectangle[0])/2,(f->rectangle[3]-f->rectangle[2])/2):glm::vec2(half);
            sites.push_back({centre,size,fraction});
        };
        if (pixel_field) {
            for (auto k : open_pixels) {
                const auto& pixel=frame.process.fracture_pixels[k];
                if (pixel.local==f->a) add_site(float(pixel.opening_fraction));
            }
        } else for (const auto k : open_channels) {
            const auto& ch = scene.gas_channels[k];
            if (ch.shell_object == object && ch.shell_thermal_volume == f->a)
                add_site(float(frame.process.channels[k].opening_fraction));
        }
    }
    if (sites.empty())
        return;
    const rupture_ink::Sampler ink(sites);
    for (const auto* f : faces) {
        constexpr unsigned subdivisions = 6;
        const auto base = unsigned(vertices.size());
        for (unsigned j = 0; j <= subdivisions; ++j)
            for (unsigned i = 0; i <= subdivisions; ++i) {
                const double a = double(i) / subdivisions, b = double(j) / subdivisions;
                const double angle = f->chart[2] + a * (f->chart[3] - f->chart[2]);
                const double r = cap ? f->chart[0] + b * (f->chart[1] - f->chart[0]) : radius;
                const double z = cap ? f->center.z : f->chart[4] + b * (f->chart[5] - f->chart[4]);
                const glm::vec3 normal =
                    cap ? glm::vec3(0, 0, f->normal.z) : glm::vec3(std::cos(angle), std::sin(angle), 0);
                glm::vec2 xy(r*std::cos(angle),r*std::sin(angle));
                if(f->cartesian_cap) {
                    xy={f->rectangle[0]+a*(f->rectangle[1]-f->rectangle[0]),
                        f->rectangle[2]+b*(f->rectangle[3]-f->rectangle[2])};
                    // Only perimeter pixels are clipped. In particular the
                    // central pixel is a square, with no polar singularity.
                    const float length=glm::length(xy);
                    if(length>f->chart[1]) xy*=float(f->chart[1])/length;
                }
                const glm::vec3 p =
                    glm::vec3(shell.position_m.x + xy.x,
                              shell.position_m.y + xy.y, shell.position_m.z + z) +
                    normal * offset;
                const glm::vec2 chart = cap ? xy
                                            : glm::vec2(radius * (angle - middle), z);
                vertices.push_back({p, normal, ink.sample(chart, dimensions)});
            }
        for (unsigned j = 0; j < subdivisions; ++j)
            for (unsigned i = 0; i < subdivisions; ++i) {
                const unsigned n = base + j * (subdivisions + 1) + i;
                for (unsigned v :
                     {n, n + 1, n + subdivisions + 1, n + 1, n + subdivisions + 2, n + subdivisions + 1})
                    indices.push_back(v);
            }
    }
}
} // namespace battery
