#include "battery_native/geometry/control_volume_geometry.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <set>

namespace battery::geometry {
namespace {
constexpr double pi = 3.14159265358979323846;
bool positive(double x) {
    return std::isfinite(x) && x > 0.;
}
bool finite(Vec3 p) {
    return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
}
Vec3 polar(double r, double theta, double z) {
    return {r * std::cos(theta), r * std::sin(theta), z};
}
double radial_center(double a, double b) {
    return (2. / 3.) * (a * a + a * b + b * b) / (a + b);
}
} // namespace
void ControlVolumes::validate_and_index() {
    if (volumes.empty())
        throw std::invalid_argument("Empty control-volume geometry");
    std::vector<std::vector<int>> rows(volumes.size());
    for (const auto& v : volumes)
        if (!positive(v.measure_m3) || !finite(v.center) || !finite(v.bounds_low) || !finite(v.bounds_high) ||
            v.bounds_low.x >= v.bounds_high.x || v.bounds_low.y >= v.bounds_high.y ||
            v.bounds_low.z >= v.bounds_high.z || v.center.x < v.bounds_low.x - 1e-12 ||
            v.center.x > v.bounds_high.x + 1e-12 || v.center.y < v.bounds_low.y - 1e-12 ||
            v.center.y > v.bounds_high.y + 1e-12 || v.center.z < v.bounds_low.z - 1e-12 ||
            v.center.z > v.bounds_high.z + 1e-12)
            throw std::invalid_argument("Invalid physical control volume");
    std::set<std::pair<int, int>> pairs;
    for (int i = 0; i < int(faces.size()); ++i) {
        const auto& f = faces[i];
        const double norm = f.normal.x * f.normal.x + f.normal.y * f.normal.y + f.normal.z * f.normal.z;
        if (f.a < 0 || f.a >= int(volumes.size()) || f.b < -1 || f.b >= int(volumes.size()) || f.a == f.b ||
            !positive(f.area_m2) || !positive(f.distance_a_m) || !finite(f.center) || !finite(f.normal) ||
            std::abs(norm - 1.) > 1e-10 || f.material_axis < 0 || f.material_axis > 2 ||
            (f.b >= 0 && (!positive(f.distance_b_m) || !f.boundary.empty())) ||
            (f.b < 0 && f.boundary.empty()))
            throw std::invalid_argument("Invalid physical control-volume face");
        if (f.b >= 0 && !pairs.emplace(std::min(f.a, f.b), std::max(f.a, f.b)).second)
            throw std::invalid_argument("Duplicate internal control-volume face");
        rows[f.a].push_back(i);
        if (f.b >= 0)
            rows[f.b].push_back(i);
    }
    offsets = {0};
    incidence.clear();
    for (const auto& row : rows) {
        incidence.insert(incidence.end(), row.begin(), row.end());
        offsets.push_back(incidence.size());
    }
}
ControlVolumes cylinder(double radius, double height, int nr, int nt, int nz, double inner, double begin,
                        double end) {
    if (!positive(radius) || !positive(height) || !std::isfinite(inner) || inner < 0 || inner >= radius ||
        nr < 1 || nt < 1 || nz < 1 || nr > 256 || nt > 256 || nz > 256 || !std::isfinite(begin) ||
        !std::isfinite(end) || !(end > begin) || end - begin > 2 * pi + 1e-12 ||
        double(nr) * nt * nz > 4000000)
        throw std::invalid_argument("Invalid cylindrical control-volume grid");
    const double dr = (radius - inner) / nr, dt = (end - begin) / nt, dz = height / nz;
    const bool periodic = std::abs(end - begin - 2 * pi) < 1e-12;
    if (periodic && nt < 4)
        throw std::invalid_argument("A periodic cylinder needs at least four angular sectors");
    if (dt > pi / 2 + 1e-12)
        throw std::invalid_argument("A cylindrical sector cannot span more than a quadrant");
    const auto index = [&](int r, int t, int z) { return r + nr * (t + nt * z); };
    ControlVolumes out;
    for (int z = 0; z < nz; ++z)
        for (int t = 0; t < nt; ++t)
            for (int r = 0; r < nr; ++r) {
                const double a = inner + r * dr, b = a + dr, lo = begin + t * dt, hi = lo + dt,
                             mid = (lo + hi) / 2;
                const double z0 = -height / 2 + z * dz, z1 = z0 + dz, zc = (z0 + z1) / 2;
                const double rc = radial_center(a, b), centroid_r = rc * std::sin(dt / 2) / (dt / 2);
                Volume v;
                v.center = polar(centroid_r, mid, zc);
                v.measure_m3 = .5 * (b * b - a * a) * dt * dz;
                v.bounds_low = {1e300, 1e300, z0};
                v.bounds_high = {-1e300, -1e300, z1};
                const auto include = [&](double rr, double th) {
                    const auto p = polar(rr, th, zc);
                    v.bounds_low.x = std::min(v.bounds_low.x, p.x);
                    v.bounds_low.y = std::min(v.bounds_low.y, p.y);
                    v.bounds_high.x = std::max(v.bounds_high.x, p.x);
                    v.bounds_high.y = std::max(v.bounds_high.y, p.y);
                };
                include(a, lo);
                include(a, hi);
                include(b, lo);
                include(b, hi);
                for (int k = int(std::floor(lo / (pi / 2))); k <= int(std::ceil(hi / (pi / 2))); ++k)
                    if (k * pi / 2 >= lo && k * pi / 2 <= hi) {
                        include(a, k * pi / 2);
                        include(b, k * pi / 2);
                    }
                out.volumes.push_back(v);
                const int id = index(r, t, z);
                auto face = [&](int neighbor, Vec3 center, Vec3 normal, double area, double da, double db,
                                int axis, const char* tag) {
                    out.faces.push_back(
                        {id, neighbor, center, normal, area, da, db, axis, tag, {a, b, lo, hi, z0, z1}});
                };
                const auto radial = polar(1, mid, 0);
                face(r + 1 < nr ? index(r + 1, t, z) : -1, polar(b, mid, zc), radial, b * dt * dz, b - rc,
                     r + 1 < nr ? radial_center(b, b + dr) - b : 0, 0, r + 1 < nr ? "" : "outer");
                if (r == 0 && a > 0)
                    face(-1, polar(a, mid, zc), {-radial.x, -radial.y, 0}, a * dt * dz, rc - a, 0, 0,
                         "inner");
                const Vec3 tangent{-std::sin(hi), std::cos(hi), 0};
                face(t + 1 < nt ? index(r, t + 1, z)
                     : periodic ? index(r, 0, z)
                                : -1,
                     polar(rc, hi, zc), tangent, dr * dz, rc * std::sin(dt / 2), rc * std::sin(dt / 2), 1,
                     t + 1 < nt || periodic ? "" : "angle_end");
                if (t == 0 && !periodic)
                    face(-1, polar(rc, lo, zc), {std::sin(lo), -std::cos(lo), 0}, dr * dz,
                         rc * std::sin(dt / 2), 0, 1, "angle_begin");
                const double cap = .5 * (b * b - a * a) * dt;
                face(z + 1 < nz ? index(r, t, z + 1) : -1, {v.center.x, v.center.y, z1}, {0, 0, 1}, cap,
                     dz / 2, dz / 2, 2, z + 1 < nz ? "" : "+z");
                if (z == 0)
                    face(-1, {v.center.x, v.center.y, z0}, {0, 0, -1}, cap, dz / 2, 0, 2, "-z");
            }
    out.validate_and_index();
    return out;
}
ControlVolumes box(Vec3 size, std::array<int, 3> n) {
    const double d[]{size.x, size.y, size.z};
    for (int k = 0; k < 3; ++k)
        if (!positive(d[k]) || n[k] < 1 || n[k] > 256)
            throw std::invalid_argument("Invalid box grid");
    if (double(n[0]) * n[1] * n[2] > 4000000)
        throw std::invalid_argument("Box exceeds 4M-volume safety limit");
    const double h[]{d[0] / n[0], d[1] / n[1], d[2] / n[2]};
    const int stride[]{1, n[0], n[0] * n[1]};
    ControlVolumes out;
    for (int z = 0; z < n[2]; ++z)
        for (int y = 0; y < n[1]; ++y)
            for (int x = 0; x < n[0]; ++x) {
                const int q[]{x, y, z}, id = x + n[0] * (y + n[1] * z);
                double lo[3], hi[3], c[3];
                for (int k = 0; k < 3; ++k) {
                    lo[k] = -d[k] / 2 + q[k] * h[k];
                    hi[k] = lo[k] + h[k];
                    c[k] = (lo[k] + hi[k]) / 2;
                }
                out.volumes.push_back(
                    {{c[0], c[1], c[2]}, {lo[0], lo[1], lo[2]}, {hi[0], hi[1], hi[2]}, h[0] * h[1] * h[2]});
                for (int k = 0; k < 3; ++k)
                    for (int sign : {-1, 1}) {
                        if (sign < 0 && q[k] != 0)
                            continue;
                        double p[]{c[0], c[1], c[2]}, normal[3]{};
                        p[k] += sign * h[k] / 2;
                        normal[k] = sign;
                        const int other = sign > 0 && q[k] + 1 < n[k] ? id + stride[k] : -1;
                        out.faces.push_back({id,
                                             other,
                                             {p[0], p[1], p[2]},
                                             {normal[0], normal[1], normal[2]},
                                             h[(k + 1) % 3] * h[(k + 2) % 3],
                                             h[k] / 2,
                                             h[k] / 2,
                                             k,
                                             other < 0 ? std::string(sign > 0 ? "+" : "-") + "xyz"[k] : "",
                                             {}});
                    }
            }
    out.validate_and_index();
    return out;
}
double cylindrical_face_overlap(const Face& a, Vec3 oa, const Face& b, Vec3 ob) {
    if (a.material_axis != b.material_axis)
        return 0.;
    if (std::hypot(oa.x - ob.x, oa.y - ob.y) > 1e-10)
        throw std::invalid_argument("Nonconcentric curved contacts require explicit intersection geometry");
    const auto overlap = [](double a0, double a1, double b0, double b1) {
        return std::max(0., std::min(a1, b1) - std::max(a0, b0));
    };
    double angle = 0.;
    for (int shift = -1; shift <= 1; ++shift)
        angle += overlap(a.chart[2], a.chart[3], b.chart[2] + shift * 2 * pi, b.chart[3] + shift * 2 * pi);
    const double z = overlap(a.chart[4] + oa.z, a.chart[5] + oa.z, b.chart[4] + ob.z, b.chart[5] + ob.z);
    const double r0 = std::max(a.chart[0], b.chart[0]), r1 = std::min(a.chart[1], b.chart[1]);
    if (a.material_axis == 0) {
        const double ra = std::hypot(a.center.x, a.center.y), rb = std::hypot(b.center.x, b.center.y);
        if (std::abs(ra - rb) > 1e-10)
            return 0.;
        if (a.normal.x * b.normal.x + a.normal.y * b.normal.y >= 0)
            return 0.;
        return ra * angle * z;
    }
    if (a.material_axis == 2) {
        if (std::abs(a.center.z + oa.z - b.center.z - ob.z) > 1e-10 || a.normal.z * b.normal.z >= 0)
            return 0.;
        if (a.cartesian_cap || b.cartesian_cap)
            return cap_pixel_overlap(a, b);
        return r1 > r0 ? .5 * (r1 * r1 - r0 * r0) * angle : 0.;
    }
    const double ta = std::atan2(a.center.y, a.center.x), tb = std::atan2(b.center.y, b.center.x);
    if (std::abs(std::remainder(ta - tb, 2 * pi)) > 1e-10 ||
        a.normal.x * b.normal.x + a.normal.y * b.normal.y >= 0)
        return 0.;
    return std::max(0., r1 - r0) * z;
}
} // namespace battery::geometry
