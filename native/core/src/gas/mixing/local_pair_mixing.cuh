#pragma once
#include "../transport/gas_device_context.cuh"
namespace battery::batched_gas {
__device__ inline double relaxed_capacity(double a, double b, double conductance_dt) {
    const double reduced = a / (a + b) * b;
    return reduced * -expm1(-conductance_dt / reduced);
}
// Zero-net-mass molecular/eddy counterexchange. Single-sweep mode evaluates it
// in the transport pair visit; bounded subcycling defers it to one matching
// pass over the full interval. Carries species and sensible heat conservatively.
__device__ inline void local_pair_mixing(kg::Node& a, kg::Node& b, const kg::Edge& edge,
        GasChannelState& channel, const kg::Settings& settings, const GasModel& model,
        double dt, double pressure_mass_rate) {
    const double g = mixing_conductance(a, b, edge, settings, model.mixing_diffusivity_m2_s,
                                       model.mixing_flow_fraction, pressure_mass_rate);
    if (!(g > 0.)) return;
    const double mass = relaxed_capacity(a.mass, b.mass, g * dt);
    auto q = mixing_transfer(a, b, settings, mass);
    const double ca = a.mass * settings.cv + a.solid_capacity;
    const double cb = b.mass * settings.cv + b.solid_capacity;
    q.energy = relaxed_capacity(ca, cb, g * settings.cv * dt) *
               (kg::temperature(a, settings) - kg::temperature(b, settings));
    a.energy -= q.energy; b.energy += q.energy;
    a.chemical -= q.chemical; b.chemical += q.chemical;
    a.oxidizer -= q.oxidizer; b.oxidizer += q.oxidizer;
    a.vapor -= q.vapor; b.vapor += q.vapor;
    a.latent -= q.latent; b.latent += q.latent;
    channel.mixed_mass_kg += mass;
    channel.transferred_energy_j += q.energy;
    channel.transferred_chemical_j += q.chemical;
    channel.transferred_oxidizer_kg += q.oxidizer;
    channel.transferred_vapor_kg += q.vapor;
    channel.transferred_latent_j += q.latent;
}
} // namespace battery::batched_gas
