#pragma once
#include "battery_native/gas/transport/kawasaki_gas_math.hpp"
#ifdef __CUDACC__
#define PACKET_HD __host__ __device__
#else
#define PACKET_HD
#endif

namespace battery::gas_region {
// Conservative prolongation of ONE coarse MC parcel. This does not solve for
// pressure, homogenize composition, or replace fine material temperatures.
// Withdrawal samples each fine inventory proportionally. Enthalpy withdrawal
// follows gas m*T; injection is spread by physical free volume. Every actual
// six-field parcel is preserved, including roundoff, at its largest weight.
PACKET_HD inline bool packet(int n, const kawasaki::Node* old, const double* q,
                             const kawasaki::Settings& s, kawasaki::Node* out) {
    if (n < 1 || n > 8) return false;
    double value[8][6], weight[8][6], total[6]{};
    const bool incoming = q[0] >= 0.;
    for (int i = 0; i < n; ++i) {
        out[i] = old[i];
        double a[6]{old[i].mass, old[i].energy, old[i].chemical,
                    old[i].oxidizer, old[i].vapor, old[i].latent};
        for (int f = 0; f < 6; ++f) {
            value[i][f] = a[f];
            weight[i][f] = incoming ? old[i].volume : a[f];
        }
        if (!incoming) weight[i][1] = old[i].mass * kawasaki::temperature(old[i], s);
        for (int f = 0; f < 6; ++f) total[f] += weight[i][f];
    }
    for (int f = 0; f < 6; ++f) {
        if (q[f] == 0.) continue;
        if (!(total[f] > 0.) || (incoming ? q[f] < 0. : q[f] > 0.)) return false;
        int largest = 0;
        for (int i = 1; i < n; ++i)
            if (weight[i][f] > weight[largest][f]) largest = i;
        double remaining = q[f];
        for (int i = 0; i < n; ++i) if (i != largest) {
            const double delta = q[f] * (weight[i][f] / total[f]);
            value[i][f] += delta;
            remaining -= delta;
        }
        value[largest][f] += remaining;
    }
    for (int i = 0; i < n; ++i) {
        for (int f = 0; f < 6; ++f)
            if (!(value[i][f] >= 0. && value[i][f] < 1e300)) return false;
        if (!(value[i][0] > 0. && value[i][1] > 0.)) return false;
        out[i].mass = value[i][0]; out[i].energy = value[i][1];
        out[i].chemical = value[i][2]; out[i].oxidizer = value[i][3];
        out[i].vapor = value[i][4]; out[i].latent = value[i][5];
    }
    return true;
}

// Routing records are the difference between coarse parcel distribution and
// flux on the original boundary faces. They are explicit internal transfers,
// not a pressure relaxation. A subsequent fine MC sweep evolves local pressure.
PACKET_HD inline bool route(int n, const kawasaki::Node* old, const kawasaki::Node* now,
                            const int* parent, const double ext[][6], double internal[][6]) {
    for (int i = 0; i < n; ++i) {
        double delta[6]{now[i].mass-old[i].mass, now[i].energy-old[i].energy,
            now[i].chemical-old[i].chemical, now[i].oxidizer-old[i].oxidizer,
            now[i].vapor-old[i].vapor, now[i].latent-old[i].latent};
        for (int f = 0; f < 6; ++f) internal[i][f] = delta[f] - ext[i][f];
    }
    for (int i = n-1; i > 0; --i) {
        if (parent[i] < 0 || parent[i] >= i) return false;
        for (int f = 0; f < 6; ++f) internal[parent[i]][f] += internal[i][f];
    }
    return true;
}
} // namespace battery::gas_region
#undef PACKET_HD
