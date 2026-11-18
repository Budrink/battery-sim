#include "battery_native/gas/transport/kinetic_connectivity.hpp"
#include "battery_native/gas/transport/kinetic_boundary.hpp"
#include "battery_native/gas/transport/kawasaki_gas_math.hpp"
#include <cuda_runtime.h>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace g = battery::gas_kinetic;
namespace rng = battery::kawasaki;
void require(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}
void checked(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}
struct Trial {
    g::Parcel parcel;
    g::Vector wall_impulse;
    double wall_heat = 0.;
    g::EventClock clock;
    unsigned invalid = 0;
};
// A finite coherent parcel in a closed cubic reservoir. Six PHYSICAL walls,
// not a six-neighbor transport stencil. Initial velocities exercise all 26
// plasma-neighborhood directions. Free thermal energy has its own operator.
__global__ void reflect_box(Trial* trials, int count, int partitions, double mean_loss) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    Trial t;
    const auto d = g::direction(i % 26);
    t.parcel = {1e-6, g::scale(d.unit, 1e-6 * 100.), .3};
    const g::Vector normals[] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
    g::Surface surfaces[6];
    g::SurfaceLedger ledger[6]{};
    for (int w = 0; w < 6; ++w)
        surfaces[w] = {normals[w], .0001, mean_loss};
    for (int part = 0; part < partitions; ++part) {
        if (!g::advance_boundary(t.parcel, t.clock, surfaces, 6, ledger, 1e-6, .003 / partitions, 71011, i))
            t.invalid = 1;
    }
    for (int w = 0; w < 6; ++w) {
        t.wall_heat += ledger[w].heat_j;
        t.wall_impulse = g::add(t.wall_impulse, ledger[w].impulse);
    }
    trials[i] = t;
}
__global__ void loss_samples(double* values, int count, double mean) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        values[i] = g::sampled_loss(mean, rng::uniform(rng::mix(61), i, 0, 0));
}
void algebra_checks() {
    double sum = 0., xx = 0., xy = 0., xxxx = 0., xxyy = 0.;
    for (int i = 0; i < 26; ++i) {
        const auto d = g::direction(i);
        sum += d.weight;
        xx += d.weight * d.unit.x * d.unit.x;
        xy += d.weight * d.unit.x * d.unit.y;
        xxxx += d.weight * std::pow(d.unit.x, 4);
        xxyy += d.weight * d.unit.x * d.unit.x * d.unit.y * d.unit.y;
        const auto reverse = g::direction(25 - i);
        require(g::dot(d.unit, reverse.unit) < -1. + 1e-14, "26-way reverse mapping");
        require(std::abs(g::angular_factor({}, g::isotropic(100.), d.unit) - 1.) < 1e-14,
                "Rest must not create angular preference");
    }
    require(std::abs(sum - 1.) < 1e-14 && std::abs(xx - 1. / 3.) < 1e-14 && std::abs(xy) < 1e-14 &&
                std::abs(xxxx - 1. / 5.) < 1e-14 && std::abs(xxyy - 1. / 15.) < 1e-14,
            "26-way isotropic quadrature moments");
    const g::Vector u{30., 40., 50.}, n{1., 0., 0.};
    const auto c = g::isotropic(100.);
    require(g::angular_factor(u, c, n) > 1. && g::angular_factor(u, c, g::scale(n, -1.)) < 1.,
            "Signed directed preference");
    // Full numerical quadrature of the Gaussian is independent of the closed form.
    for (double z : {-16., -12.1, -12., -3., 0., 3., 12.}) {
        long double integral = 0.;
        const long double h = .0005L, end = std::max(15., z + 15.);
        for (long double x = h / 2.; x < end; x += h)
            integral += x * std::exp(-.5L * (x - z) * (x - z)) / std::sqrt(2.L * acosl(-1.L)) * h;
        const double formula = g::positive_speed(z, 1.);
        require(std::abs(formula - double(integral)) < 2e-5 * double(integral) + 1e-70,
                "Positive-speed Gaussian moment / cancellation");
    }
    for (double f : {0., .1, .5, 1.}) {
        g::Parcel p{.002, g::scale(u, .002), 37.};
        const double k = g::kinetic_energy(p);
        const auto result = g::wall_event(p, n, f);
        require(std::abs(k - g::kinetic_energy(p) - result.heat_to_wall) < 1e-14, "Wall-event energy ledger");
        require(p.internal_energy == 37. && p.mass == .002, "Impact changed advected internal heat/mass");
        const auto residual = g::add(g::add(p.momentum, result.wall_impulse), g::scale(u, -.002));
        require(g::dot(residual, residual) < 1e-28, "Wall-event momentum ledger");
        require(result.velocity.x <= 0. && result.velocity.y == u.y && result.velocity.z == u.z,
                "Normal reflection / tangential slip");
    }
    require(std::abs(1. - g::event_probability(3., .7) -
                     std::pow(1. - g::event_probability(3., .7 / 32.), 32)) < 1e-14,
            "Physical-time survival law");
}
std::vector<Trial> run(int partitions, double loss) {
    constexpr int count = 26 * 256;
    Trial* device = nullptr;
    checked(cudaMalloc(&device, count * sizeof(Trial)));
    reflect_box<<<(count + 127) / 128, 128>>>(device, count, partitions, loss);
    checked(cudaGetLastError());
    std::vector<Trial> result(count);
    checked(cudaMemcpy(result.data(), device, count * sizeof(Trial), cudaMemcpyDeviceToHost));
    checked(cudaFree(device));
    for (int i = 0; i < count; ++i) {
        const auto& t = result[i];
        require(!t.invalid, "Boundary CUDA event failure");
        require(std::abs(g::kinetic_energy(t.parcel) + t.wall_heat - .005) < 1e-13,
                "CUDA global kinetic/wall heat conservation");
        require(t.parcel.internal_energy == .3 && t.parcel.mass == 1e-6,
                "CUDA impact duplicated thermal exchange");
        const auto residual =
            g::add(g::add(t.parcel.momentum, t.wall_impulse), g::scale(g::direction(i % 26).unit, -1e-4));
        require(g::dot(residual, residual) < 1e-26, "CUDA global momentum conservation");
    }
    return result;
}
int main() {
    try {
        algebra_checks();
        for (double loss : {0., .2, .5, 1.}) {
            const auto a = run(1, loss), b = run(7, loss), c = run(128, loss);
            double heat = 0.;
            unsigned long long events = 0;
            for (std::size_t i = 0; i < a.size(); ++i) {
                for (const auto* q : {&b[i], &c[i]}) {
                    require(a[i].clock.events == q->clock.events, "Step partition changed wall event count");
                    require(std::abs(a[i].wall_heat - q->wall_heat) < 1e-14,
                            "Step partition changed wall heat");
                    const auto dp = g::add(a[i].parcel.momentum, g::scale(q->parcel.momentum, -1.));
                    require(g::dot(dp, dp) < 1e-26, "Step partition changed reflected momentum");
                }
                heat += a[i].wall_heat;
                events += a[i].clock.events;
            }
            if (loss == 0.)
                require(heat == 0., "Elastic wall creates heat");
            else
                require(heat > 0., "Inelastic wall never heated");
            std::cout << "CUDA_BOUNDARY,loss_mean=" << loss << ",events=" << events
                      << ",mean_wall_heat_J=" << heat / a.size() << ",partitions=1/7/128,passed\n";
        }
        constexpr int count = 131072;
        double* device = nullptr;
        checked(cudaMalloc(&device, count * sizeof(double)));
        for (double mean : {.1, .5, .9}) {
            loss_samples<<<count / 256, 256>>>(device, count, mean);
            std::vector<double> values(count);
            checked(cudaMemcpy(values.data(), device, count * sizeof(double), cudaMemcpyDeviceToHost));
            double sum = 0.;
            for (double x : values) {
                require(x >= 0. && x <= 1., "Invalid loss sample");
                sum += x;
            }
            require(std::abs(sum / count - mean) < .004, "Diagnostic loss distribution mean");
        }
        checked(cudaFree(device));
        std::cout << "26-direction kinetic closure + conservative CUDA wall events: passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
