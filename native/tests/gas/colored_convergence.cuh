#pragma once
#include <array>
#include <chrono>

// Independent ensembles of the production pair transition, including the same
// shuffled matching order for a star graph. No chemistry or separate heat law.
namespace convergence {
constexpr int checkpoints = 5;
constexpr int maximum_nodes = 4;
constexpr unsigned samples = 131072;
struct Value { double temperature, moved_mass, moved_energy; };
struct Trial {
    Value values[checkpoints][maximum_nodes]{};
    unsigned errors = 0;
    unsigned long long saturated = 0;
};

__host__ __device__ inline void fixture(kg::Node* nodes, int count, double ratio) {
    for (int i = 0; i < count; ++i) {
        nodes[i] = {};
        nodes[i].volume = (i ? .7 + .3 * i : 1.) * 1e-6;
        const double temperature = i ? 300. + 20. * i : 400.;
        const double pressure = i ? 3e5 / ratio : 3e5;
        nodes[i].mass = pressure * nodes[i].volume / (287. * temperature);
        nodes[i].energy = nodes[i].mass * 1000. * temperature;
    }
}

__global__ void trajectories(Trial* results, int count, double ratio, double dt,
                             double fraction, double time_scale) {
    const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    kg::Node nodes[maximum_nodes], initial[maximum_nodes];
    fixture(nodes, count, ratio);
    for (int i = 0; i < count; ++i) initial[i] = nodes[i];
    kg::Settings settings;
    settings.packet_fraction = fraction;
    battery::GasModel model;
    model.kawasaki_seed = 5831 + index;
    kg::Clock clocks[3]{};
    battery::GasChannelState channels[3]{};
    kg::Edge edges[3]{};
    gd::Arrival arrivals[maximum_nodes]{};
    for (int e = 0; e < count - 1; ++e) {
        edges[e].a = 0;
        edges[e].b = e + 1;
        edges[e].area = (e + 1) * 2e-8 * time_scale;
        edges[e].cd = .7;
        channels[e].open = true;
        channels[e].effective_area_m2 = edges[e].area;
    }
    // Checkpoints at .25, .5, 1, 1.5, 2 s for the slow (.01) fixture.
    const double times[checkpoints] = {.0025, .005, .01, .015, .02};
    double sums[checkpoints][maximum_nodes]{};
    const int steps = static_cast<int>(.02 / (time_scale * dt) + .5);
    const double window = 1.; // partial startup window for the fast fixture
    Trial result;
    results[index].saturated = 0;
    for (int step = 0; step < steps; ++step) {
        double before[maximum_nodes];
        for (int i = 0; i < count; ++i) before[i] = kg::temperature(nodes[i], settings);
        int order[3];
        bg::shuffle_kawasaki_maps(order, count - 1, model.kawasaki_seed, clocks[0].batches);
        for (int j = 0; j < count - 1; ++j) {
            const int e = order[j];
            bg::Proposal proposal{};
            bg::colored_pair(e, nodes, edges[e], channels[e], clocks[e], settings, model,
                             dt, dt, proposal, nullptr, nullptr, arrivals, &results[index].saturated);
        }
        const double start = step * dt, end = (step + 1) * dt;
        for (int k = 0; k < checkpoints; ++k) {
            const double at = times[k] / time_scale;
            const double lo = fmax(start, fmax(0., at - window));
            const double hi = fmin(end, at);
            for (int i = 0; i < count; ++i) {
                const double temperature = kg::temperature(nodes[i], settings);
                if (hi > lo) {
                    const double slope = (temperature - before[i]) / dt;
                    sums[k][i] += (hi - lo) * (before[i] + .5 * slope * (hi + lo - 2. * start));
                }
                if (fabs(end - at) < dt * 1e-5)
                    result.values[k][i] = {sums[k][i] / fmin(at, window),
                        nodes[i].mass - initial[i].mass, nodes[i].energy - initial[i].energy};
            }
        }
        double mass = 0., energy = 0.;
        for (int i = 0; i < count; ++i) {
            mass += nodes[i].mass - initial[i].mass;
            energy += nodes[i].energy - initial[i].energy;
            if (!(nodes[i].mass > 0. && nodes[i].energy > 0.)) ++result.errors;
        }
        if (fabs(mass) > 1e-17 || fabs(energy) > 1e-10) ++result.errors;
    }
    result.saturated = results[index].saturated;
    results[index] = result;
}

std::array<Value, maximum_nodes> exact(int count, double ratio, double time, double time_scale) {
    kg::Node initial[maximum_nodes];
    fixture(initial, count, ratio);
    constexpr double gamma = 1.287, cv = 1000., R = 287.;
    const double aperture = .7 * 2e-8 * time_scale * count * (count - 1) / 2.;
    const double q0 = aperture * 3e5 * std::sqrt(gamma / (R * 400.) *
                      std::pow(2. / (gamma + 1.), (gamma + 1.) / (gamma - 1.)));
    const double x = std::pow(1. + (gamma - 1.) * q0 * time / (2. * initial[0].mass),
                             -2. / (gamma - 1.));
    const double lost_mass = initial[0].mass * (1. - x);
    const double lost_energy = initial[0].energy * (1. - std::pow(x, gamma));
    std::array<Value, maximum_nodes> out{};
    out[0] = {400. * std::pow(x, gamma - 1.), -lost_mass, -lost_energy};
    const double pd = 3e5 * std::pow(x, gamma);
    for (int i = 1; i < count; ++i) {
        const double share = 2. * i / (count * (count - 1));
        const double mass = initial[i].mass + share * lost_mass;
        const double energy = initial[i].energy + share * lost_energy;
        out[i] = {energy / (cv * mass), share * lost_mass, share * lost_energy};
        if (R * energy / (cv * initial[i].volume) / pd >=
            std::pow(2. / (gamma + 1.), gamma / (gamma - 1.)))
            throw std::runtime_error("Convergence reference no longer choked");
    }
    return out;
}

struct Moment {
    double sum = 0., square = 0.;
    void add(double x) { sum += x; square += x * x; }
    double mean() const { return sum / samples; }
    double sem() const { return std::sqrt(std::max(0., square - sum * sum / samples) /
                                        (samples * double(samples - 1))); }
};

void run(double fraction, bool fast = false) {
    Trial* device;
    checked(cudaMalloc(&device, samples * sizeof(Trial)));
    std::vector<Trial> host(samples);
    double worst_t = 0., worst_m = 0., worst_e = 0., worst_t_sd = 0.;
    bool passed = true;
    std::cout << std::setprecision(12)
              << "CONVERGENCE_HEADER,nodes,ratio,scale,dt,time,node,T_exact,T_mean,T_sem,"
                 "dm_exact,dm_mean,dm_sem,dE_exact,dE_mean,dE_sem\n";
    const auto started = std::chrono::steady_clock::now();
    const double scale = fast ? 1. : .01;
    const std::array<double, 2> intervals = fast ? std::array<double, 2>{.0003125, .000078125}
                                               : std::array<double, 2>{.025, .005};
    for (int count : {2, 4}) for (double ratio : {10., 30.})
    for (double dt : intervals) {
        trajectories<<<samples / 128, 128>>>(device, count, ratio, dt, fraction, scale);
        checked(cudaGetLastError());
        checked(cudaMemcpy(host.data(), device, samples * sizeof(Trial), cudaMemcpyDeviceToHost));
        for (const auto& trial : host)
            if (trial.errors || trial.saturated) throw std::runtime_error("Convergence ledger, saturation or positivity failure");
        const double times[checkpoints] = {.0025, .005, .01, .015, .02};
        for (int k = 0; k < checkpoints; ++k) {
            const double at = times[k] / scale, duration = std::min(at, 1.);
            auto reference = exact(count, ratio, at, scale);
            for (auto& r : reference) r.temperature = 0.;
            constexpr int quadrature = 8192;
            for (int j = 0; j < quadrature; ++j) {
                const auto sample = exact(count, ratio, at - duration + duration * (j + .5) / quadrature, scale);
                for (int i = 0; i < count; ++i) reference[i].temperature += sample[i].temperature / quadrature;
            }
            for (int i = 0; i < count; ++i) {
                Moment t, m, e;
                for (const auto& trial : host) {
                    const auto& value = trial.values[k][i];
                    t.add(value.temperature); m.add(value.moved_mass); e.add(value.moved_energy);
                }
                const auto& r = reference[i];
                // Confidence bound INSIDE 1%, never 1% plus a large noise allowance.
                const double et = (std::abs(t.mean() - r.temperature) + 4. * t.sem()) / r.temperature;
                const double em = (std::abs(m.mean() - r.moved_mass) + 4. * m.sem()) / std::abs(r.moved_mass);
                const double ee = (std::abs(e.mean() - r.moved_energy) + 4. * e.sem()) / std::abs(r.moved_energy);
                worst_t = std::max(worst_t, et); worst_m = std::max(worst_m, em); worst_e = std::max(worst_e, ee);
                worst_t_sd = std::max(worst_t_sd, t.sem() * std::sqrt(samples) / r.temperature);
                passed &= et <= .01 && em <= .01 && ee <= .01;
                std::cout << "CONVERGENCE," << count << ',' << ratio << ',' << scale << ',' << dt << ','
                          << at << ',' << i << ',' << r.temperature << ',' << t.mean() << ',' << t.sem()
                          << ',' << r.moved_mass << ',' << m.mean() << ',' << m.sem()
                          << ',' << r.moved_energy << ',' << e.mean() << ',' << e.sem() << '\n';
            }
        }
    }
    checked(cudaFree(device));
    std::cout << "CONVERGENCE_SUMMARY fraction=" << fraction << " temperature_bound=" << worst_t
              << " transferred_mass_bound=" << worst_m << " transferred_energy_bound=" << worst_e
              << " single_trajectory_temperature_SD=" << worst_t_sd
              << " wall_s=" << std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count()
              << " passed=" << passed << '\n';
    if (!passed) throw std::runtime_error("One-percent analytical convergence not achieved");
}
} // namespace convergence
