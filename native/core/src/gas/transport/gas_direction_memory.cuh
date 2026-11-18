#pragma once
#include "gas_device_context.cuh"
#include "battery_native/gas/transport/kinetic_connectivity.hpp"

namespace battery::batched_gas {

// Snapshot incoming momentum flux before the pressure solve. One writer per
// node, no pair-of-edges tensor, atomics or fitted lifetime/strength.
__device__ inline void gather_momentum(cooperative_groups::grid_group grid, int tid, int stride, int count,
                                       const int* offsets, const int* incidence, const kg::Edge* edges,
                                       const kg::Node* nodes, const GasChannelState* channels,
                                       const gas_direction::Direction* directions,
                                       const gas_direction::Memory* memory,
                                       gas_direction::Arrival* arrivals) {
    for (int i = tid; i < count; i += stride) {
        gas_direction::Arrival a;
        for (int j = offsets[i]; j < offsets[i + 1]; ++j) {
            const int e = incidence[j];
            const auto& edge = edges[e];
            const double q = memory[e].face_flow_kg_s;
            const bool forward = q >= 0.;
            if ((forward ? edge.b : edge.a) != i || !channels[e].open ||
                !(channels[e].effective_area_m2 > 0. && edge.cd > 0.))
                continue;
            const double rho =
                .5 * (nodes[edge.a].mass / nodes[edge.a].volume + nodes[edge.b].mass / nodes[edge.b].volume);
            // Reconstruct incoming velocity from time-averaged FACE fluxes,
            // then mass-flux-weight it spatially. Do not square a random packet.
            const double velocity = gas_direction::face_velocity(q, rho, channels[e].effective_area_m2);
            const double sign = forward ? 1. : -1.;
            const auto& m = memory[e];
            const bool reflected = m.arrival_owner == i;
            const double speed =
                reflected
                    ? sqrt(2. * m.kinetic_j / (rho * channels[e].effective_area_m2 * directions[e].length_m))
                    : fabs(velocity);
            const double weight = fabs(q) * speed;
            const double nx = reflected ? m.arrival_x : sign * directions[e].x;
            const double ny = reflected ? m.arrival_y : sign * directions[e].y;
            const double nz = reflected ? m.arrival_z : sign * directions[e].z;
            a.weight += weight;
            a.x += weight * nx;
            a.y += weight * ny;
            a.z += weight * nz;
            a.mass_rate += fabs(q);
            a.vx += weight * nx;
            a.vy += weight * ny;
            a.vz += weight * nz;
        }
        arrivals[i] = a;
    }
    grid.sync();
}

__device__ inline gas_direction::Operator
momentum_operator(const kg::Node& a, const kg::Node& b, double pa, double pb, const kg::Edge& open,
                  const kg::Settings& settings, const GasModel& model,
                  const gas_direction::Direction& geometry, const gas_direction::Memory& memory,
                  const gas_direction::Arrival& incoming_a, const gas_direction::Arrival& incoming_b,
                  double dt, const kg::FlowConstants* constants = nullptr) {
    if (!(open.area > 0. && open.cd > 0.))
        return {};
    const double rho = .5 * (a.mass / a.volume + b.mass / b.volume);
    const double inertance = geometry.length_m / open.area;
    const bool forward = pa - pb + inertance * memory.flow_kg_s / dt >= 0.;
    const auto& incoming = forward ? incoming_a : incoming_b;
    const double turning =
        model.kinetic_angular_connectivity ? 0. : gas_direction::turn_loss(incoming, geometry, forward);
    double angular = 1.;
    if (model.kinetic_angular_connectivity && incoming.mass_rate > 0.) {
        const double sign = forward ? 1. : -1.;
        const gas_kinetic::Vector velocity{incoming.vx / incoming.mass_rate, incoming.vy / incoming.mass_rate,
                                           incoming.vz / incoming.mass_rate};
        const gas_kinetic::Vector normal{sign * geometry.x, sign * geometry.y, sign * geometry.z};
        angular = gas_kinetic::angular_factor(
            velocity, gas_kinetic::isotropic(settings.R * kg::temperature(forward ? a : b, settings)),
            normal);
        if (!(angular > 0.))
            return {};
    }
    // Existing compressible orifice law supplies the quasi-steady quadratic loss.
    // Away from exactly zero dp it has a finite quadratic limit.
    auto donor = pa >= pb ? a : b, receiver = pa >= pb ? b : a;
    const double high = fmax(pa, pb), low = fmin(pa, pb);
    const double gap = fmax(high - low, fmax(1e-6, high * 1e-6));
    const double td = kg::temperature(donor, settings), tr = kg::temperature(receiver, settings);
    donor.mass = (low + gap) * donor.volume / (settings.R * td);
    receiver.mass = low * receiver.volume / (settings.R * tr);
    donor.energy = (donor.solid_capacity + settings.cv * donor.mass) * td;
    receiver.energy = (receiver.solid_capacity + settings.cv * receiver.mass) * tr;
    const double steady = kg::flow(donor, receiver, open, settings, constants);
    const double quadratic =
        gap / (steady * steady * angular * angular) + turning / (2. * rho * open.area * open.area);
    const double linear =
        gas_direction::laminar_resistance(model.dynamic_viscosity_pa_s, geometry.length_m, open.area, rho) /
        (angular * open.stencil_weight);
    // Scale the QUASI-STEADY capacity, never multiply stored velocity every
    // step. Inertance is unchanged: no timestep-dependent free acceleration.
    return gas_direction::implicit_flow(memory.flow_kg_s, pa - pb, dt, inertance, linear, quadratic);
}

// K uses the actual reconciled transfer, not an unlimited proposal.
__device__ inline double accepted_kinetic(const Proposal& p, const kg::Edge& edge,
                                          const GasChannelState& channel, const kg::Node* next,
                                          const gas_direction::Direction& direction, double dt) {
    if (!(channel.open && channel.effective_area_m2 > 0. && edge.cd > 0.))
        return 0.;
    const double rho =
        .5 * (next[edge.a].mass / next[edge.a].volume + next[edge.b].mass / next[edge.b].volume);
    return gas_direction::kinetic_energy(p.mass / dt, direction.length_m, channel.effective_area_m2, rho);
}

} // namespace battery::batched_gas
