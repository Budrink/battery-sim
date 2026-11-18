#include "../../core/src/gas/transport/colored_kawasaki.cuh"
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <algorithm>
#include <vector>

namespace kg = battery::kawasaki;
namespace bg = battery::batched_gas;

// Exercise the production parcel acceptor, not a CPU replacement solver.
// Macroscopic inventories must still permit negative entropy events: the
// explicitly numerical parcel weight uses specific entropy, not delta_S/kB.
__global__ void sample(unsigned* counts, double* expected) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    kg::Settings s;
    kg::Node a{}, b{};
    a.mass = b.mass = 1e-6;
    a.volume = b.volume = a.mass * s.R * 400. / 1e5;
    a.energy = b.energy = a.mass * s.cv * 400.;
    a.chemical = .2 * a.energy;
    a.oxidizer = .1 * a.mass;
    a.vapor = .2 * a.mass;
    a.latent = .1 * a.energy;
    const auto before_a = a, before_b = b;
    const double dm = .03 * a.mass;
    const auto delta = kg::parcel_entropy_change(a, b, dm, kg::packet_energy(a, dm, s), 0., s);
    auto scaled_a = a, scaled_b = b;
    constexpr double scale = 1e6;
    scaled_a.mass *= scale;
    scaled_b.mass *= scale;
    scaled_a.energy *= scale;
    scaled_b.energy *= scale;
    scaled_a.volume *= scale;
    scaled_b.volume *= scale;
    const auto scaled_delta = kg::parcel_entropy_change(
        scaled_a, scaled_b, dm * scale, kg::packet_energy(scaled_a, dm * scale, s), 0., s);
    if (fabs(scaled_delta.value / (dm * scale * s.R) - delta.value / (dm * s.R)) > 1e-10)
        atomicAdd(counts + 1, 1u);
    if (i == 0) {
        expected[0] = exp(delta.value / (dm * s.R));
        expected[1] = delta.value / (dm * s.R);
    }
    const bool accepted = bg::accept_kawasaki_parcel(a, b, dm, s, kg::uniform(197, 0, i, 0));
    if (accepted) atomicAdd(counts, 1u);
    const auto conserved = [](double x, double y, double scale) {
        return fabs(x - y) <= 1e-12 * scale;
    };
    if (!conserved(a.mass + b.mass, before_a.mass + before_b.mass, before_a.mass) ||
        !conserved(a.energy + b.energy, before_a.energy + before_b.energy, before_a.energy) ||
        !conserved(a.chemical + b.chemical, before_a.chemical, before_a.chemical) ||
        !conserved(a.oxidizer + b.oxidizer, before_a.oxidizer, before_a.oxidizer) ||
        !conserved(a.vapor + b.vapor, before_a.vapor, before_a.vapor) ||
        !conserved(a.latent + b.latent, before_a.latent, before_a.latent))
        atomicAdd(counts + 1, 1u);
    if (!accepted && (a.mass != before_a.mass || b.mass != before_b.mass ||
                      a.energy != before_a.energy || b.energy != before_b.energy))
        atomicAdd(counts + 1, 1u);
    if (bg::accept_kawasaki_parcel(a, b, 2. * a.mass, s, .1))
        atomicAdd(counts + 1, 1u);
}

// Full production pair update: an open equilibrium edge must fluctuate in
// BOTH directions. A solid barrier must still be exactly impermeable.
__global__ void directions(unsigned* counts, double* moments) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    kg::Settings settings;
    battery::GasModel model;
    model.kawasaki_seed = 137 + i;
    settings.packet_fraction = .03125;
    kg::Node nodes[2]{};
    for (auto& n : nodes) {
        n.mass = 1e-6;
        n.energy = n.mass * settings.cv * 400.;
        n.volume = n.mass * settings.R * 400. / 1e5;
    }
    kg::Edge edge{};
    edge.a = 0;
    edge.b = 1;
    edge.area = 1e-8;
    const battery::gas_direction::Arrival empty{};
    const auto link = bg::kawasaki_connection(nodes[0], nodes[1], edge, settings, model,
                                             .001, nullptr, nullptr, empty, empty);
    if (!(link.s.ab > 0. && link.s.ba > 0.) || link.s.ab != link.s.ba)
        atomicAdd(counts + 2, 1u);
    auto higher = nodes[1];
    higher.mass *= 1.01;
    higher.energy *= 1.01;
    const auto uphill = bg::kawasaki_connection(nodes[0], higher, edge, settings, model,
                                               .001, nullptr, nullptr, empty, empty);
    if (!(uphill.s.ab > 0. && uphill.s.ba > 0. &&
          battery::directed_kawasaki::acceptance(uphill.s, true) > 0.))
        atomicAdd(counts + 2, 1u);
    auto closed = edge;
    closed.area = 0.;
    const auto blocked = bg::kawasaki_connection(nodes[0], nodes[1], closed, settings, model,
                                                .001, nullptr, nullptr, empty, empty);
    if (blocked.s.attempt_rate != 0.) atomicAdd(counts + 2, 1u);
    auto partial = edge;
    partial.area *= .25;
    const auto aperture = bg::kawasaki_connection(nodes[0], nodes[1], partial, settings, model,
                                                 .001, nullptr, nullptr, empty, empty);
    if (fabs(aperture.s.ab / link.s.ab - .25) > 1e-12 ||
        fabs(aperture.s.ba / link.s.ba - .25) > 1e-12)
        atomicAdd(counts + 2, 1u);
    battery::GasChannelState channel{};
    channel.open = true;
    channel.effective_area_m2 = edge.area;
    kg::Clock clock{};
    bg::Proposal accepted{};
    bg::colored_pair(0, nodes, edge, channel, clock, settings, model, .001, .001,
                     accepted, nullptr, nullptr, nullptr);
    if (channel.transferred_kg > 0.) atomicAdd(counts, 1u);
    if (channel.transferred_kg < 0.) atomicAdd(counts + 1, 1u);
    const double relative = channel.transferred_kg / 1e-6;
    atomicAdd(moments, relative);
    atomicAdd(moments + 1, relative * relative);
    if (fabs(nodes[0].mass + nodes[1].mass - 2e-6) > 1e-18 ||
        fabs(nodes[0].energy + nodes[1].energy - .8) > 1e-12)
        atomicAdd(counts + 2, 1u);
    if (clock.batches != 1 || clock.events > 1)
        atomicAdd(counts + 2, 1u);
    // Huge rate*time cannot create repeated events. A closed edge must still
    // count its visit, so map shuffling does not stall behind a closed edge 0.
    const auto first_events = clock.events;
    bg::colored_pair(0, nodes, edge, channel, clock, settings, model, 1e6, 1e6,
                     accepted, nullptr, nullptr, nullptr);
    if (clock.batches != 2 || clock.events - first_events > 1)
        atomicAdd(counts + 2, 1u);
    channel.open = false;
    const auto closed_events = clock.events;
    bg::colored_pair(0, nodes, edge, channel, clock, settings, model, 1e6, 1e6,
                     accepted, nullptr, nullptr, nullptr);
    if (clock.batches != 3 || clock.events != closed_events)
        atomicAdd(counts + 2, 1u);
}

void checked(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}
int main() {
    try {
        for (int size : {0, 1, 2, 26, 97, 512}) {
            std::vector<int> order(size), repeat(size), sorted(size);
            bool changed = size < 2;
            bg::shuffle_kawasaki_maps(repeat.data(), size, 137, 0);
            for (unsigned epoch = 0; epoch < 20; ++epoch) {
                bg::shuffle_kawasaki_maps(order.data(), size, 137, epoch);
                changed |= order != repeat;
                sorted = order;
                std::sort(sorted.begin(), sorted.end());
                for (int j = 0; j < size; ++j)
                    if (sorted[j] != j) throw std::runtime_error("Map omitted or repeated");
                bg::shuffle_kawasaki_maps(sorted.data(), size, 137, epoch);
                if (sorted != order) throw std::runtime_error("Map RNG is not reproducible");
            }
            if (!changed) throw std::runtime_error("Map order never changes");
        }
        unsigned* counts;
        double* expected;
        checked(cudaMalloc(&counts, 2 * sizeof(unsigned)));
        checked(cudaMemset(counts, 0, 2 * sizeof(unsigned)));
        checked(cudaMalloc(&expected, 2 * sizeof(double)));
        constexpr unsigned n = 65536;
        sample<<<n / 256, 256>>>(counts, expected);
        checked(cudaGetLastError());
        unsigned totals[2];
        double weights[2];
        checked(cudaMemcpy(totals, counts, sizeof(totals), cudaMemcpyDeviceToHost));
        checked(cudaMemcpy(weights, expected, sizeof(weights), cudaMemcpyDeviceToHost));
        checked(cudaFree(counts));
        checked(cudaFree(expected));
        const double measured = double(totals[0]) / n;
        const double sem = sqrt(weights[0] * (1. - weights[0]) / n);
        std::cout << "negative specific ds/R=" << weights[1] << "; expected P=" << weights[0]
                  << "; sampled P=" << measured << "; SEM=" << sem
                  << "; ledger errors=" << totals[1] << '\n';
        if (!(weights[0] > 0. && weights[0] < 1.) || !totals[0] || totals[1] ||
            fabs(measured - weights[0]) > 5. * sem)
            throw std::runtime_error("Boltzmann parcel acceptance/ledger regression");
        checked(cudaMalloc(&counts, 3 * sizeof(unsigned)));
        checked(cudaMemset(counts, 0, 3 * sizeof(unsigned)));
        checked(cudaMalloc(&expected, 2 * sizeof(double)));
        checked(cudaMemset(expected, 0, 2 * sizeof(double)));
        directions<<<n / 256, 256>>>(counts, expected);
        checked(cudaGetLastError());
        unsigned signs[3];
        double moments[2];
        checked(cudaMemcpy(signs, counts, sizeof(signs), cudaMemcpyDeviceToHost));
        checked(cudaMemcpy(moments, expected, sizeof(moments), cudaMemcpyDeviceToHost));
        checked(cudaFree(counts));
        checked(cudaFree(expected));
        const double mean = moments[0] / n;
        const double error = sqrt(fmax(0., moments[1] / n - mean * mean) / (n - 1));
        std::cout << "Equilibrium pair: forward=" << signs[0] << " backward=" << signs[1]
                  << " mean dm/m=" << mean << " SEM=" << error << " errors=" << signs[2] << '\n';
        if (!signs[0] || !signs[1] || signs[2] || fabs(mean) > 5. * error)
            throw std::runtime_error("Directed proposal veto or biased equilibrium exchange");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
