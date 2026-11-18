#pragma once

// Used by colored_transport_accuracy.cpp: exercise the production CUDA adapter,
// never the legacy standalone Kawasaki implementation. The reference below does
// not call the production flow, packet-energy, cap or pressure-solver functions.
struct AnalyticMoment {
    double sum = 0., square = 0.;
    int count = 0;
    void add(double x) {
        sum += x;
        square += x * x;
        ++count;
    }
    double mean() const {
        return sum / count;
    }
    double sem() const {
        return count > 1 ? std::sqrt(std::max(0., square - sum * sum / count) / (count * (count - 1))) : 0.;
    }
};

Scenario choked_fixture(int count) {
    auto s = scene(count, 2e-8);
    s.gas_model.directional_inertia = false;
    s.gas_model.mixing_diffusivity_m2_s = 0.;
    s.gas_model.reactive_transit = false;
    for (int i = 0; i < count; ++i) {
        auto& g = s.gas_compartments[i];
        g.volume_m3 = i == 0 ? 1e-6 : (0.7 + .3 * i) * 1e-6;
        g.initial_temperature_k = i == 0 ? 400. : 300. + 20. * i;
        g.initial_mass_kg = (i == 0 ? 3e5 : 1e4) * g.volume_m3 / (287. * g.initial_temperature_k);
        g.initial_chemical_j = 0.;
        g.reaction_rate_per_s = 0.;
        if (i) {
            auto& e = s.gas_channels[i - 1];
            e.from = 0;
            e.area_m2 = i * 2e-8;
        }
    }
    return s;
}

// cv=1000, R=287, gamma=1+R/cv. From dU=-cp*T*dm_out:
// T/T0=(m/m0)^(gamma-1). Choked q=q0*(m/m0)^((gamma+1)/2), hence
// x=m/m0=[1+(gamma-1)*q0*t/(2*m0)]^[-2/(gamma-1)].
// For several choked outlets, q0 is their sum and each recipient gets its
// constant Cd*A share of both lost mass and enthalpy. All reservoirs are finite.
State choked_exact(const Scenario& s, double t) {
    constexpr double cv = 1000., R = 287., gamma = 1.287;
    const auto& donor = s.gas_compartments[0];
    const double m0 = donor.initial_mass_kg, T0 = donor.initial_temperature_k;
    const double p0 = m0 * R * T0 / donor.volume_m3;
    double aperture = 0.;
    for (const auto& e : s.gas_channels)
        aperture += e.area_m2 * e.discharge_coefficient;
    const double q0 = aperture * p0 *
                      std::sqrt(gamma / (R * T0) * std::pow(2. / (gamma + 1.), (gamma + 1.) / (gamma - 1.)));
    const double x = std::pow(1. + (gamma - 1.) * q0 * t / (2. * m0), -2. / (gamma - 1.));
    State y(s.gas_compartments.size());
    y[0] = {m0 * x, m0 * cv * T0 * std::pow(x, gamma)};
    const double lost_m = m0 - y[0][0], lost_u = m0 * cv * T0 - y[0][1];
    const double pd = R / cv * y[0][1] / donor.volume_m3;
    const double critical = std::pow(2. / (gamma + 1.), gamma / (gamma - 1.));
    for (const auto& e : s.gas_channels) {
        const auto& g = s.gas_compartments[e.to];
        const double share = e.area_m2 * e.discharge_coefficient / aperture;
        y[e.to] = {g.initial_mass_kg + share * lost_m,
                   g.initial_mass_kg * cv * g.initial_temperature_k + share * lost_u};
        const double pr = R / cv * y[e.to][1] / g.volume_m3;
        require(pr / pd < critical, "Analytical choked solution used beyond its domain");
    }
    return y;
}

void analytical_blowdown() {
    // Coarse single-visit windows deliberately carry broad parcels. Use a
    // larger ensemble than the old many-event path; keep accuracy tolerances.
    constexpr int samples = 256;
    std::cout << "ANALYTIC_HEADER,nodes,refinement,time_s,node,mass_exact_kg,mass_mean_kg,mass_sem_kg,"
                 "temperature_exact_k,temperature_mean_k,temperature_sem_k,"
                 "outflow_exact_kg,outflow_mean_kg,outflow_sem_kg\n";
    bool passed = true;
    for (int nodes : {2, 4}) {
        const auto base = choked_fixture(nodes);
        double coarse_relative_sem = 0.;
        for (double refinement : {1., .25, .0625}) {
            auto s = base;
            // The outer physical step stays 5 ms. Refine the gas sweep window
            // together with preferred parcel granularity. Alpha alone is NOT
            // refinement when the single-visit moment needs a larger support.
            // These are diagnostic windows, not a production timestep change.
            s.gas_model.coupled_transport_interval_s = .005 * refinement;
            s.gas_model.kawasaki_packet_fraction *= refinement;
            for (double t : {.005, .01, .02}) {
                const auto exact = choked_exact(s, t);
                std::vector<AnalyticMoment> m(nodes), temp(nodes), outflow(nodes), energy(nodes);
                for (int seed = 71; seed < 71 + samples; ++seed) {
                    const auto result = run(s, true, t, .005, seed);
                    for (int i = 0; i < nodes; ++i) {
                        m[i].add(result.gas[i].mass_kg);
                        temp[i].add(result.gas[i].temperature_k);
                        energy[i].add(result.gas[i].energy_j +
                                      1000. * result.gas[i].mass_kg * 298.15);
                        double transferred = 0.;
                        for (int j = 0; j < int(s.gas_channels.size()); ++j)
                            if (i == 0 || s.gas_channels[j].to == i)
                                transferred += result.channels[j].transferred_kg;
                        outflow[i].add(transferred);
                    }
                }
                double worst_relative_sem = 0.;
                for (int i = 0; i < nodes; ++i) {
                    const double dm = std::abs(exact[i][0] - s.gas_compartments[i].initial_mass_kg);
                    const double T = exact[i][1] / (1000. * exact[i][0]);
                    std::cout << "ANALYTIC," << nodes << ',' << refinement << ',' << t << ',' << i << ','
                              << exact[i][0] << ',' << m[i].mean() << ',' << m[i].sem() << ',' << T << ','
                              << temp[i].mean() << ',' << temp[i].sem() << ',' << dm << ','
                              << outflow[i].mean() << ',' << outflow[i].sem() << '\n';
                    std::cout << "THERMAL_MOMENT," << nodes << ',' << refinement << ',' << t << ',' << i
                              << ',' << exact[i][1] << ',' << energy[i].mean() << ',' << energy[i].sem()
                              << ',' << T << ',' << temp[i].mean()
                              << ',' << energy[i].mean() / (1000. * m[i].mean()) << '\n';
                    // Judge transported mass, not the much larger resident mass.
                    passed &= std::abs(outflow[i].mean() - dm) <= .02 * dm + 4 * outflow[i].sem();
                    passed &= std::abs(temp[i].mean() - T) <= .5 + 4 * temp[i].sem();
                    if (i > 0)
                        worst_relative_sem = std::max(worst_relative_sem, outflow[i].sem() / dm);
                }
                if (t == .02 && refinement == 1.)
                    coarse_relative_sem = worst_relative_sem;
                if (t == .02 && refinement == .0625)
                    require(worst_relative_sem < .5 * coarse_relative_sem,
                            "Numerical refinement does not reduce MC outlet scatter");
            }
        }
    }
    require(passed, "Analytical choked-flow ensemble mismatch (2% mass / 0.5 K + 4 SEM)");
    std::cout << "Analytical finite-reservoir blowdown passed; " << samples << " seeds per case\n";
}
