#pragma once
#include "gas_direction_memory.cuh"
#include "battery_native/gas/transport/directed_kawasaki.hpp"
#include "battery_native/gas/transport/kawasaki_proposal_energy.hpp"
#include "battery_native/gas/transport/kawasaki_flux_moments.hpp"

namespace battery::batched_gas {
struct KawasakiConnection {
    directed_kawasaki::Connectivity s;
    double momentum_flow = 0.;
};

// Accept the full proposed parcel with its Boltzmann entropy weight, or leave
// both nodes untouched. Negative entropy is NOT an inadmissible inventory.
// Mechanical energy is settled separately; never burn kinetic energy merely
// to force acceptance of an otherwise unlikely random proposal.
__device__ inline bool accept_kawasaki_parcel(kg::Node& donor, kg::Node& receiver, double mass,
                                              const kg::Settings& settings, double uniform,
                                              double* accepted_energy = nullptr) {
    if (!(mass > 0. && mass < donor.mass))
        return false;
    const double fraction = mass / donor.mass;
    const double energy = kg::packet_energy(donor, mass, settings);
    if (!(donor.energy > energy && receiver.energy + energy > 0.))
        return false;
    const auto entropy = kg::parcel_entropy_change(donor, receiver, mass, energy, 0., settings);
    if (!kg::boltzmann_accept(entropy.value / mass, settings.R, uniform))
        return false;
    auto a = donor, b = receiver;
    a.mass -= mass;
    b.mass += mass;
    a.energy -= energy;
    b.energy += energy;
    a.chemical -= donor.chemical * fraction;
    b.chemical += donor.chemical * fraction;
    a.oxidizer -= donor.oxidizer * fraction;
    b.oxidizer += donor.oxidizer * fraction;
    a.vapor -= donor.vapor * fraction;
    b.vapor += donor.vapor * fraction;
    a.latent -= donor.latent * fraction;
    b.latent += donor.latent * fraction;
    donor = a;
    receiver = b;
    if (accepted_energy) *accepted_energy = energy;
    return true;
}

// One-sided kinetic crossing intensity (1/s). Both signs of the thermal
// velocity distribution have support. Cd, open area, stencil and material
// resistance apply once; the neighbour's pressure is NOT a proposal veto.
__device__ inline double thermal_escape_intensity(const kg::Node& donor, const kg::Edge& edge,
                                                  const kg::Settings& settings, double normal_velocity,
                                                  const kg::FlowConstants* constants = nullptr) {
    const double variance = settings.R * kg::temperature(donor, settings);
    const double gamma = 1. + settings.R / settings.cv;
    // Retain the existing channel's free-discharge capacity (choked limit),
    // not a new fitted clock. Only angular bias comes from half-space thermal
    // velocities. The RECEIVER pressure no longer zeros the proposal support.
    const double thermal = sqrt(variance / (2. * 3.14159265358979323846));
    const double angular = normal_velocity == 0. ? 1. :
        gas_kinetic::positive_speed(normal_velocity, variance) / thermal;
    // Preserve the original multiplication order; only the invariant power is cached.
    const double power = constants ? constants->sonic_power
                                  : pow(2. / (gamma + 1.), (gamma + 1.) / (gamma - 1.));
    const double speed = sqrt(variance * gamma * power) * angular;
    return edge.stencil_weight * edge.cd * edge.area / donor.volume * speed /
           sqrt(edge.hydraulic_resistance_factor);
}

// Inertia and incoming direction determine ONE net physical flux. Reconstruct
// two positive crossing intensities with this accepted first moment. The
// Boltzmann factor remains in each random trial, not an extra drift multiplier.
// No sign gate, pressure deadband, or prescribed q*dt parcel is used here.
__device__ inline KawasakiConnection
kawasaki_connection(const kg::Node& a, const kg::Node& b, const kg::Edge& edge, const kg::Settings& settings,
                    const GasModel& model, double horizon, const gas_direction::Direction* direction,
                    const gas_direction::Memory* memory, const gas_direction::Arrival& incoming_a,
                    const gas_direction::Arrival& incoming_b, const kg::FlowConstants* constants = nullptr,
                    double sampling_horizon = -1.) {
    if (!(edge.area > 0. && edge.cd > 0. && a.mass > 0. && b.mass > 0.))
        return {};
    const double pa = kg::pressure(a, settings), pb = kg::pressure(b, settings);
    double signed_capacity;
    if (memory) {
        const auto law = momentum_operator(a, b, pa, pb, edge, settings, model, *direction, *memory,
                                           incoming_a, incoming_b, horizon, constants);
        signed_capacity = law.mobility * (pa - pb) + law.bias;
    } else {
        const auto c = constants ? *constants : kg::flow_constants(settings);
        signed_capacity = pa >= pb ? kg::flow(a, b, edge, settings, &c) : -kg::flow(b, a, edge, settings, &c);
    }
    // Thermal crossings determine symmetric activity, NOT a second pressure
    // drift. Pressure/incoming momentum occur once, in signed_capacity.
    const double ab = thermal_escape_intensity(a, edge, settings, 0., constants);
    const double ba = thermal_escape_intensity(b, edge, settings, 0., constants);
    // A zero sampling horizon estimates the work needed at the requested
    // packet granularity without enlarging its support. Mechanical inertia
    // still uses the physical horizon, not this scheduling-only estimate.
    const auto s = kg::flux_connectivity(a, b, settings,
        sampling_horizon >= 0. ? sampling_horizon : horizon, signed_capacity, ab, ba);
    return {s, signed_capacity};
}

// Momentum is the mechanical state of the connection; the accepted face flux
// is measured separately and drives the directional arrival tensor. Never infer
// kinetic energy by squaring the instantaneous mass of a rare MC packet / dt.
// Exchange only kinetic/sensible energy here, not mass. If the finite window
// cannot pay the proposed kinetic reservoir, keep its affordable part.
__device__ inline void settle_kawasaki_momentum(kg::Node& a, kg::Node& b, gas_direction::Memory& memory,
                                                const gas_direction::Direction& direction,
                                                const kg::Edge& edge, const kg::Settings& settings,
                                                double proposed_flow) {
    const double rho = .5 * (a.mass / a.volume + b.mass / b.volume);
    double target = edge.area > 0.
                        ? gas_direction::kinetic_energy(proposed_flow, direction.length_m, edge.area, rho)
                        : 0.;
    // Equal withdrawals must leave both thermal inventories positive. This is
    // energy availability, not a demand for monotone thermal entropy.
    const double affordable = memory.kinetic_j + 2. * fmin(a.energy, b.energy) * (1. - 1e-12);
    if (target > affordable) {
        proposed_flow *= sqrt(affordable / target);
        target = affordable;
    }
    a.energy += .5 * (memory.kinetic_j - target);
    b.energy += .5 * (memory.kinetic_j - target);
    memory.kinetic_j = target;
    memory.flow_kg_s = proposed_flow;
}
} // namespace battery::batched_gas
