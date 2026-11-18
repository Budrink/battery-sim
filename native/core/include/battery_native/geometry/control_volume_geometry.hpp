#pragma once
#include "battery_native/model/model.hpp"
#include <vector>

namespace battery::geometry {
// Solver-facing geometry: indices and physical measures, never an implicit
// assumption that the volume equals the product of three display dimensions.
struct Volume {
    Vec3 center;
    Vec3 bounds_low, bounds_high;
    double measure_m3 = 0.;
};
struct Face {
    int a = -1, b = -1; // b < 0: boundary; normal points OUT of a
    Vec3 center, normal;
    double area_m2 = 0.;
    double distance_a_m = 0., distance_b_m = 0.;
    int material_axis = 0;
    std::string boundary; // empty for an internal face
    // Optional curved-surface chart [r0,r1,theta0,theta1,z0,z1].
    std::array<double, 6> chart{};
    // A Cartesian cap pixel clipped by a concentric disk. The chart still
    // carries the disk radius and axial interval; bounds are [x0,x1,y0,y1].
    bool cartesian_cap = false;
    std::array<double, 4> rectangle{};
};
struct ControlVolumes {
    std::vector<Volume> volumes;
    std::vector<Face> faces;
    // An explicit graph makes periodic neighbours and non-Cartesian degree
    // available to mechanics, transport and the renderer from one source.
    std::vector<int> offsets, incidence;
    void validate_and_index();
};

// Cylindrical finite volumes. Uniform radius/angle/height cuts; no fictitious
// cube corners. Angular periodicity is represented by an ordinary shared face.
// A radial interval starting at zero is a sector, not a zero-volume point.
ControlVolumes cylinder(double radius, double height, int radial, int angular, int axial,
                        double inner_radius = 0., double angle_begin = 0.,
                        double angle_end = 6.2831853071795864769);
ControlVolumes box(Vec3 size, std::array<int, 3> divisions);
ControlVolumes pixel_disk(double radius, double thickness, int across);
double disk_rectangle_area(double radius, const std::array<double, 4>& bounds);
double cap_pixel_overlap(const Face&, const Face&);
void add_cylindrical_shell(Scenario&, const ShellConfig&);
double cylindrical_face_overlap(const Face&, Vec3 origin_a, const Face&, Vec3 origin_b);
} // namespace battery::geometry
