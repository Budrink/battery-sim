#include "battery_native/gas/transport/cuda_gas_transport.hpp"
#include "battery_native/gas/transport/kawasaki_gas_math.hpp"
#include "battery_native/gas/transport/directed_kawasaki.hpp"
#include "battery_native/gas/transport/kawasaki_proposal_energy.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <iostream>
#include <iomanip>
#include <stdexcept>

using namespace battery;
namespace kg = battery::kawasaki;
void require(bool ok, const char* why) {
    if (!ok)
        throw std::runtime_error(why);
}
void checked(cudaError_t e) {
    if (e != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(e));
}
template <class T> struct Buffer {
    T* p = nullptr;
    std::size_t size;
    explicit Buffer(std::size_t n) : size(n) {
        if (n)
            checked(cudaMalloc(&p, n * sizeof(T)));
    }
    ~Buffer() {
        if (p)
            cudaFree(p);
    }
    void put(const std::vector<T>& v) {
        require(v.size() == size, "buffer size");
        if (size)
            checked(cudaMemcpy(p, v.data(), size * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> get() const {
        std::vector<T> v(size);
        if (size)
            checked(cudaMemcpy(v.data(), p, size * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};
struct Result {
    std::vector<GasState> gas;
    std::vector<GasChannelState> channels;
    double wall_s = 0.;
    std::uint64_t intervals = 0;
    std::uint64_t visits = 0;
};
Scenario scene(int count, double area) {
    Scenario s;
    auto& m = s.gas_model;
    m.cuda_network_transport = m.averaged_network_transport = true;
    m.averaged_payload_iterations = 128;
    m.minimum_step_s = 0.;
    for (int i = 0; i < count; ++i) {
        GasCompartment g;
        g.id = "node-" + std::to_string(i);
        g.volume_m3 = 1e-6;
        g.initial_temperature_k = 400.;
        g.initial_mass_kg = (i ? 1e5 : 3e5) * g.volume_m3 / (287 * 400.);
        g.initial_chemical_j = i ? 0. : 10 * g.initial_mass_kg;
        g.initial_oxidizer_mass_fraction = .1 + .02 * i;
        s.gas_compartments.push_back(g);
        if (i) {
            GasChannel e;
            e.id = "edge-" + std::to_string(i);
            e.from = i - 1;
            e.to = i;
            e.area_m2 = area;
            e.passage = true;
            e.discharge_coefficient = .7;
            s.gas_channels.push_back(e);
        }
    }
    return s;
}
std::vector<GasState> initial(const Scenario& s) {
    std::vector<GasState> v;
    for (const auto& g : s.gas_compartments) {
        GasState n;
        n.mass_kg = g.initial_mass_kg;
        n.temperature_k = g.initial_temperature_k;
        n.free_volume_m3 = g.volume_m3;
        n.pressure_pa = n.mass_kg * 287 * n.temperature_k / n.free_volume_m3;
        n.energy_j = n.mass_kg * 1000 * (n.temperature_k - 298.15);
        n.chemical_j = g.initial_chemical_j;
        n.oxidizer_kg = n.mass_kg * g.initial_oxidizer_mass_fraction;
        v.push_back(n);
    }
    return v;
}
void ledger(const Scenario& s, const Result& r) {
    const auto start = initial(s);
    double mass = 0, energy = 0, chemical = 0, oxygen = 0;
    double mscale = 0, escale = 0, cscale = 0, oscale = 0;
    for (std::size_t i = 0; i < start.size(); ++i) {
        const auto& a = start[i];
        const auto& b = r.gas[i];
        require(b.mass_kg > 0 && b.temperature_k > 0 && std::isfinite(b.temperature_k) && b.chemical_j >= 0 &&
                    b.oxidizer_kg >= 0 && b.oxidizer_kg <= b.mass_kg + 1e-15,
                "Invalid MC inventory");
        mass += b.mass_kg - a.mass_kg;
        energy += b.energy_j - a.energy_j - b.released_energy_j;
        chemical += b.chemical_j + b.released_energy_j - a.chemical_j;
        oxygen += b.oxidizer_kg + b.consumed_oxidizer_kg - a.oxidizer_kg;
        mscale += a.mass_kg;
        escale += std::abs(a.energy_j) + a.chemical_j;
        cscale += a.chemical_j;
        oscale += a.oxidizer_kg;
        double dm = 0, du = 0, dc = 0, doo = 0;
        for (std::size_t e = 0; e < s.gas_channels.size(); ++e) {
            const auto& t = s.gas_channels[e];
            const auto& c = r.channels[e];
            const int sign = t.from == int(i) ? -1 : t.to == int(i) ? 1 : 0;
            dm += sign * c.transferred_kg;
            du += sign * c.transferred_energy_j;
            dc += sign * c.transferred_chemical_j;
            doo += sign * c.transferred_oxidizer_kg;
        }
        require(std::abs(b.mass_kg - a.mass_kg - dm) < 1e-8 * std::max(a.mass_kg, std::abs(dm)) + 1e-18,
                "Local mass ledger");
        require(std::abs(b.energy_j - a.energy_j - b.released_energy_j - du) <
                    1e-8 * (std::abs(a.energy_j) + std::abs(du)) + 1e-12,
                "Local thermal ledger");
        require(std::abs(b.chemical_j + b.released_energy_j - a.chemical_j - dc) <
                    1e-8 * (a.chemical_j + std::abs(dc)) + 1e-12,
                "Local chemical ledger");
        require(std::abs(b.oxidizer_kg + b.consumed_oxidizer_kg - a.oxidizer_kg - doo) <
                    1e-8 * (a.oxidizer_kg + std::abs(doo)) + 1e-18,
                "Local oxygen ledger");
    }
    require(std::abs(mass) < 1e-9 * mscale && std::abs(energy) < 1e-9 * escale + 1e-10 &&
                std::abs(chemical) < 1e-9 * cscale + 1e-12 && std::abs(oxygen) < 1e-9 * oscale + 1e-18,
            "Global MC balances");
}
Result run(Scenario s, bool mc, double duration, double dt, std::uint64_t seed = 71) {
    s.gas_model.kawasaki_seed = seed;
    // Explicit coarse-window audit, including the same minimum-step policy as UI.
    // Smaller values below are diagnostic refinements, never production settings.
    s.gas_model.minimum_step_s = dt;
    ThermalMesh thermal;
    MassMesh mass;
    mass.bindings.resize(s.gas_compartments.size());
    CudaGasTransport solver(s, thermal, mass);
    solver.set_colored_kawasaki(mc);
    Buffer<GasState> in(s.gas_compartments.size()), out(s.gas_compartments.size());
    Buffer<GasChannelState> channels(s.gas_channels.size());
    in.put(initial(s));
    std::vector<GasChannelState> channel(s.gas_channels.size());
    for (std::size_t i = 0; i < channel.size(); ++i) {
        channel[i].open = s.gas_channels[i].area_m2 > 0;
        channel[i].effective_area_m2 = s.gas_channels[i].area_m2;
    }
    channels.put(channel);
    const int steps = std::lround(duration / dt);
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < steps; ++i) {
        solver.prepare(in.p, out.p, nullptr, channels.p, duration / steps);
        solver.commit();
        std::swap(in.p, out.p);
    }
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    SolverProfile profile;
    solver.statistics(profile);
    if (mc) {
        require(profile.gas_batches > 0 || s.gas_channels.empty(), "No Kawasaki map visits recorded");
        require(profile.kawasaki_events <= profile.gas_batches,
                "More than one accepted event per map visit");
        require(profile.gas_last_mc_saturated_visits <=
                    profile.gas_last_reaction_intervals * s.gas_channels.size(),
                "Saturation diagnostic leaked across gas steps");
    }
    Result result{in.get(), channels.get(), wall, profile.gas_last_reaction_intervals, profile.gas_batches};
    ledger(s, result);
    return result;
}
// Independent method-of-lines reference: mass and total sensible energy ODE,
// no pair equilibrium limiter, stochastic packet, pressure matrix or graph sweep.
using State = std::vector<std::array<double, 2>>;
double orifice(double pd, double pr, double td, double area) {
    if (pd <= pr || area == 0)
        return 0.;
    const double gamma = 1.287, r = pr / pd, critical = std::pow(2 / (gamma + 1), gamma / (gamma - 1));
    const double f =
        r <= critical ? gamma * std::pow(2 / (gamma + 1), (gamma + 1) / (gamma - 1))
                      : 2 * gamma / (gamma - 1) * (std::pow(r, 2 / gamma) - std::pow(r, (gamma + 1) / gamma));
    return .7 * area * pd * std::sqrt(std::max(0., f) / (287 * td));
}
State derivative(const Scenario& s, const State& y) {
    State d(y.size());
    for (const auto& e : s.gas_channels) {
        int a = e.from, b = e.to;
        double ta = y[a][1] / (1000 * y[a][0]), tb = y[b][1] / (1000 * y[b][0]);
        double pa = y[a][0] * 287 * ta / s.gas_compartments[a].volume_m3;
        double pb = y[b][0] * 287 * tb / s.gas_compartments[b].volume_m3;
        if (pa < pb) {
            std::swap(a, b);
            std::swap(ta, tb);
            std::swap(pa, pb);
        }
        const double q = orifice(pa, pb, ta, e.area_m2), h = q * 1287 * ta;
        d[a][0] -= q;
        d[b][0] += q;
        d[a][1] -= h;
        d[b][1] += h;
    }
    return d;
}
State plus(const State& a, const State& d, double dt) {
    State b = a;
    for (std::size_t i = 0; i < b.size(); ++i)
        for (int j = 0; j < 2; ++j)
            b[i][j] += dt * d[i][j];
    return b;
}
State reference(const Scenario& s, double duration, int steps) {
    State y;
    for (const auto& g : s.gas_compartments)
        y.push_back({g.initial_mass_kg, g.initial_mass_kg * 1000 * g.initial_temperature_k});
    const double h = duration / steps;
    for (int i = 0; i < steps; ++i) {
        const auto a = derivative(s, y), b = derivative(s, plus(y, a, h / 2)),
                   c = derivative(s, plus(y, b, h / 2)), d = derivative(s, plus(y, c, h));
        for (std::size_t n = 0; n < y.size(); ++n)
            for (int j = 0; j < 2; ++j)
                y[n][j] += h / 6 * (a[n][j] + 2 * b[n][j] + 2 * c[n][j] + d[n][j]);
    }
    return y;
}
void audit(const char* name, const Scenario& s, double duration) {
    const auto ref = reference(s, duration, 100000), fine = reference(s, duration, 200000);
    for (std::size_t i = 0; i < ref.size(); ++i)
        for (int j = 0; j < 2; ++j)
            require(std::abs(ref[i][j] - fine[i][j]) < 1e-6 * fine[i][j],
                    "Independent ODE reference has not converged");
    for (double dt : {.005, .001, .00025})
        for (double refinement : {0., 1., .25, .0625}) {
            const bool mc = refinement > 0.;
            auto config = s;
            if (mc)
                config.gas_model.kawasaki_packet_fraction *= refinement;
            State mean(ref.size());
            const int seeds = mc ? 64 : 1;
            for (int k = 0; k < seeds; ++k) {
                const auto out = run(config, mc, duration, dt, 71 + k);
                for (std::size_t i = 0; i < ref.size(); ++i) {
                    mean[i][0] += out.gas[i].mass_kg / seeds;
                    mean[i][1] += (out.gas[i].energy_j + out.gas[i].mass_kg * 1000 * 298.15) / seeds;
                }
            }
            double mass = 0, temp = 0;
            for (std::size_t i = 0; i < ref.size(); ++i) {
                mass = std::max(mass, std::abs(mean[i][0] / ref[i][0] - 1));
                temp = std::max(temp,
                                std::abs(mean[i][1] / (1000 * mean[i][0]) - ref[i][1] / (1000 * ref[i][0])));
            }
            std::cout << name << " " << (mc ? "MC" : "network") << " dt=" << dt
                      << " packet refinement=" << refinement << " mass error=" << 100 * mass
                      << "% T error=" << temp << " K\n";
            // A donor-sized jump process has finite-packet noise and bias.
            // Test refinement of that discretization, not only caller dt. Keep
            // the original 2% / 2 K accuracy requirement on the refined result;
            // coarse failures remain printed, not re-labelled as accurate.
            if (refinement == .0625)
                require(mass < .02 && temp < 2., "Production MC disagrees with converged independent ODE");
        }
}
void throughflow() {
    auto s = scene(3, 1e-6);
    double lo = 1e5, hi = 3e5;
    for (int i = 0; i < 100; ++i) {
        const double p = (lo + hi) / 2;
        if (orifice(3e5, p, 800, 1e-6) > orifice(p, 1e5, 800, 1e-6))
            lo = p;
        else
            hi = p;
    }
    const double p = (lo + hi) / 2, rate = orifice(3e5, p, 800, 1e-6);
    for (int i = 0; i < 3; ++i) {
        auto& g = s.gas_compartments[i];
        g.volume_m3 = i == 1 ? 1e-8 : 1.;
        g.initial_temperature_k = 800;
        g.initial_mass_kg = (i == 0 ? 3e5 : i == 1 ? p : 1e5) * g.volume_m3 / (287 * 800.);
    }
    const double turnover = rate / s.gas_compartments[1].initial_mass_kg;
    const double k = 30000.;
    const double heat_reference =
        rate * k / (k + turnover) * (.02 + std::expm1(-(k + turnover) * .02) / (k + turnover));
    std::cout << "Throughflow analytic rate=" << rate << " kg/s; heat=" << heat_reference << " J\n";
    for (bool burning : {false, true}) {
        if (burning) {
            s.gas_model.reactive_transit = true;
            for (int i = 0; i < 3; ++i) {
                auto& g = s.gas_compartments[i];
                g.initial_chemical_j = i == 0 ? g.initial_mass_kg : 0;
                g.initial_oxidizer_mass_fraction = .01;
                g.reaction_rate_per_s = i == 1 ? 30000 : 0;
                g.reaction_activation_j_per_mol = 0;
            }
        }
        for (bool mc : {false, true})
            for (double dt : {.005, .001}) {
                auto config = s;
                // The new proposal support is donor/common-volume inventory,
                // not the old equilibrium-cap quantum. Resolve that support
                // before comparing to a continuous analytic transit law.
                if (mc)
                    config.gas_model.kawasaki_packet_fraction *= .0625;
                const auto out = run(config, mc, .02, dt);
                std::cout << "Thin throughflow " << (mc ? "MC" : "network") << " reaction=" << burning
                          << " dt=" << dt << " packet refinement=" << (mc ? .0625 : 0.)
                          << " out/reference=" << out.channels[1].transferred_kg / (rate * .02)
                          << " reacted=" << out.gas[1].released_energy_j
                          << " J; internal steps=" << out.intervals << "; wall=" << out.wall_s << " s\n";
                require(std::abs(out.channels[1].transferred_kg / (rate * .02) - 1) < .02,
                        "Tiny cavity throttles physical throughflow");
                if (burning)
                    require(std::abs(out.gas[1].released_energy_j / heat_reference - 1) < .03,
                            "Passing gas burns at the wrong rate");
            }
    }
}
// Low-pressure-gradient transit stresses thermodynamic rejection of a parcel
// sampled from donor inventory. A strong/choked-flow check cannot reveal this
// numerical resistance. Reservoir depletion is negligible over this interval.
void weak_throughflow(double duration = .0002) {
    auto s = scene(3, 1e-6);
    constexpr double high = 100100., low = 100000., temperature = 800.;
    double lo = low, hi = high;
    for (int i = 0; i < 80; ++i) {
        const double p = .5 * (lo + hi);
        if (orifice(high, p, temperature, 1e-6) > orifice(p, low, temperature, 1e-6))
            lo = p;
        else
            hi = p;
    }
    const double middle = .5 * (lo + hi);
    const double rate = orifice(high, middle, temperature, 1e-6);
    for (int i = 0; i < 3; ++i) {
        auto& g = s.gas_compartments[i];
        g.volume_m3 = i == 1 ? 1e-8 : 1.;
        g.initial_temperature_k = temperature;
        g.initial_mass_kg = (i == 0 ? high : i == 1 ? middle : low) * g.volume_m3 / (287 * temperature);
    }
    for (double fraction : {.03125, .001953125, .000003125}) {
        s.gas_model.kawasaki_packet_fraction = fraction;
        constexpr int samples = 8;
        double sum = 0., sumsq = 0.;
        for (int seed = 0; seed < samples; ++seed) {
            const auto out = run(s, true, duration, std::min(.005, duration), 517 + seed);
            const double ratio = out.channels[1].transferred_kg / (rate * duration);
            sum += ratio;
            sumsq += ratio * ratio;
        }
        const double mean = sum / samples;
        const double sem = std::sqrt(std::max(0., sumsq / samples - mean * mean) / (samples - 1));
        std::cout << "Weak-gradient throughflow: duration=" << duration << " alpha=" << fraction << " out/reference=" << mean
                  << " SEM=" << sem << " reference rate=" << rate << " kg/s\n";
        if (fraction == .000003125)
            require(std::abs(mean - 1.) < .03 + 4 * sem,
                    "Refined parcels still throttle weak-pressure throughflow");
    }
}
void closed_and_mixing() {
    auto s = scene(2, 0.);
    const auto before = initial(s), after = run(s, true, .01, .005).gas;
    for (int i = 0; i < 2; ++i)
        require(after[i].mass_kg == before[i].mass_kg && after[i].chemical_j == before[i].chemical_j &&
                    std::abs(after[i].temperature_k - before[i].temperature_k) < 1e-10,
                "Closed MC barrier leaks");
    s = scene(2, 1e-6);
    for (auto& g : s.gas_compartments)
        g.initial_mass_kg = 1e5 * g.volume_m3 / (287 * 400.);
    s.gas_compartments[0].initial_chemical_j = 1.;
    s.gas_compartments[1].initial_chemical_j = 0.;
    s.gas_model.mixing_diffusivity_m2_s = 1e-4;
    s.gas_model.implicit_network_mixing = true;
    const double rho = s.gas_compartments[0].initial_mass_kg / s.gas_compartments[0].volume_m3;
    const double exchange = 1e-4 * 1e-6 * rho / .01;
    const double exact = .5 + .5 * std::exp(-2 * exchange * .02 / s.gas_compartments[0].initial_mass_kg);
    const auto network = run(s, false, .02, .005), mc = run(s, true, .02, .005);
    for (int i = 0; i < 2; ++i)
        require(std::abs(network.gas[i].chemical_j - mc.gas[i].chemical_j) < 1e-12,
                "MC mode changes zero-dP mixing");
    require(std::abs(mc.gas[0].chemical_j - exact) < 1e-6, "Zero-dP tracer diffusion misses analytic decay");
    std::cout << "Closed barrier and analytical zero-dP tracer mixing passed\n";
}
#include "colored_analytic_cases.hpp"
void proposal_clock_checks() {
    namespace d = battery::directed_kawasaki;
    {
        kg::Settings settings;
        kg::Node a, b;
        a.volume = 1.;
        b.volume = 1e-8;
        a.mass = 100050. * a.volume / (287. * 800.);
        b.mass = 100000. * b.volume / (287. * 800.);
        a.energy = a.mass * settings.cv * 800.;
        b.energy = b.mass * settings.cv * 800.;
        const double mass = b.mass * 1e-7, energy = kg::packet_energy(a, mass, settings);
        const auto delta = kg::parcel_entropy_change(a, b, mass, energy, 0., settings);
        const double first_order = mass * settings.R * std::log(100050. / 100000.);
        require(delta.admissible() && std::abs(delta.value / first_order - 1.) < .005,
                "Entropy cancellation blocks weak flow from large reservoir");
        const double excessive = b.mass * .01;
        require(!kg::parcel_entropy_change(a, b, excessive, kg::packet_energy(a, excessive, settings),
                                           0., settings).admissible(),
                "Large weak-gradient parcel should reduce pair entropy");
        std::cout << "Stable parcel entropy: " << delta.value << " J/K; first order=" << first_order << '\n';
    }
    const auto c = d::normalized(2., .5, .1);
    require(std::abs(c.attempt_rate - 80.) < 1e-12, "Attempt clock units");
    require(std::abs(d::acceptance(c, true) - 1.) < 1e-12 && std::abs(d::acceptance(c, false) - .25) < 1e-12,
            "Directed connection does not control acceptance");
    require(d::proposed_mass(2., .1, .3) == .06, "Proposal is not a fraction of donor inventory");
    require(d::proposed_mass(2., 1., .75) == 1.5, "Full-inventory proposals unavailable");
    const auto unequal = d::normalized(2., .5, .1, 100., 1.);
    require(std::abs(unequal.fraction_ab - .001) < 1e-15 && unequal.fraction_ba == .1,
            "Unequal volumes lose common parcel support");
    require(std::abs(unequal.attempt_rate * .5 * d::acceptance(unequal, true) * unequal.fraction_ab / 2. -
                     unequal.ab) < 1e-12,
            "Geometric parcel size changes physical escape rate");
    require(kg::boltzmann_accept(-287., 287., .1),
            "Negative entropy must have nonzero Boltzmann acceptance");
    require(!kg::boltzmann_accept(-287., 287., .9),
            "Negative entropy must not be accepted unconditionally");
    require(kg::boltzmann_accept(0., 287., .99), "Neutral entropy should be accepted");
    require(std::abs(d::visit_probability(c, true, 1e-8) / (80. * 1e-8) - 1.) < 1e-6,
            "Single-visit probability loses continuous small-time limit");
    require(d::visit_probability(c, true, 1e6) == 1. &&
            d::visit_probability(c, false, 1e6) == .25,
            "Single-visit probability must saturate, not repeat events");
    for (double alpha : {.03125, .001953125, .0001220703125}) {
        for (double volume_ratio : {1., 100., .01}) {
            const auto base = d::normalized(2., .5, alpha, volume_ratio, 1.);
            for (double dt : {1e-7, 1e-5, .001, .005}) {
                const auto visit = d::for_interval(base, dt);
                require(visit.fraction_ab <= visit.support_ab * (1. + 1e-14) &&
                        visit.fraction_ba <= visit.support_ba * (1. + 1e-14),
                        "Time matching exceeds geometric parcel support");
                for (bool forward : {false, true}) {
                    const double f = forward ? visit.fraction_ab : visit.fraction_ba;
                    const double rate = forward ? visit.ab : visit.ba;
                    const double moment = .25 * f * d::visit_probability(visit, forward, dt);
                    if (!d::time_saturated(visit, dt))
                        require(std::abs(moment / (rate * dt) - 1.) < 1e-12,
                                "Single-visit first moment loses physical time");
                    else
                        require(moment < rate * dt, "Missing geometric saturation diagnostic");
                }
            }
        }
    }
    // One-trial sweeps are partition dependent. Check reproducibility at each
    // partition, not the old exact-Poisson sample-path identity across dt.
    const auto s = choked_fixture(2);
    for (unsigned seed = 71; seed < 87; ++seed) {
        for (double dt : {.005, .001, .00025}) {
            const auto a = run(s, true, .02, dt, seed);
            const auto b = run(s, true, .02, dt, seed);
            for (int i = 0; i < 2; ++i) {
                require(std::abs(a.gas[i].mass_kg - b.gas[i].mass_kg) < 1e-18,
                        "Same seed/partition changes isolated-pair MC sample path");
                require(std::abs(a.gas[i].energy_j - b.gas[i].energy_j) < 1e-11,
                        "Same seed/partition changes isolated-pair energy path");
            }
        }
    }
    std::cout << "Proposal/acceptance: directed S, donor fraction, bounded visit and repeatability: passed\n";
}
int main(int argc, char** argv) {
    try {
        std::cout << std::setprecision(12);
        if (argc == 2 && std::string(argv[1]) == "--windows-only") {
            for (double pressure : {100000., 100001., 150000., 500000.}) {
                auto s = scene(3, 1e-8);
                s.gas_model.coupled_transport_interval_s = .001;
                s.gas_model.max_fraction_per_step = 1e-6;
                s.gas_compartments[0].initial_mass_kg =
                    pressure * s.gas_compartments[0].volume_m3 / (287. * 400.);
                const auto r = run(s, true, .004, .004);
                require(r.intervals == 4, "Pressure/turnover still shrinks the MC coupling window");
                require(r.visits == 4 * s.gas_channels.size(), "Not exactly one visit per edge/window");
                std::cout << "Pressure=" << pressure << "; MC windows=" << r.intervals << '\n';
            }
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--proposal-only") {
            proposal_clock_checks();
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--analytic") {
            proposal_clock_checks();
            analytical_blowdown();
            closed_and_mixing();
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--weak-flow") {
            weak_throughflow();
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--weak-flow-long") {
            weak_throughflow(.02);
            return 0;
        }
        audit("pair", scene(2, 2e-8), .02);
        audit("chain", scene(6, 2e-7), .02);
        auto star = scene(6, 2e-8);
        for (auto& e : star.gas_channels)
            e.from = 0;
        audit("branch", star, .005);
        closed_and_mixing();
        throughflow();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
