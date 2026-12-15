#pragma once
#include "implicit_gas_mixing.cuh" // shared scratch layout, not its iterative solver

namespace battery::batched_gas {
__device__ inline double warp_sum(double x) {
    for (int shift = 16; shift; shift /= 2) x += __shfl_down_sync(0xffffffff, x, shift);
    return __shfl_sync(0xffffffff, x, 0);
}
// One warp per star. Eliminate each finite wall analytically from backward
// Euler: k_p=dt*G_p*C_p/(C_p+dt*G_p), T_g'=(C_g*T_g+sum(k_p*T_p))/(C_g+sum(k_p)).
// This is a LOCAL scalar formula, not an iterative graph solve. Conserves
// energy and has a maximum principle for every dt, including nearly empty gas.
__device__ inline void film_star(int id, kg::Node* nodes, const kg::Settings& settings,
                                 const GasFilmView& films, MixSolveState* work, double dt) {
    const int lane = threadIdx.x % 32;
    const auto& star = films.stars;
    auto& gas = nodes[id];
    const double tg = kg::temperature(gas, settings);
    const double cg = gas.mass * settings.cv + gas.solid_capacity;
    double weighted = 0., total = 0.;
    for (int group = star.offsets[id]+lane; group < star.offsets[id+1]; group += 32) {
        const int solid = star.solids[group];
        const double ts = work[solid].x[0], cs = films.capacity[solid];
        double g = 0.;
        for (int j = star.patch_offsets[group]; j < star.patch_offsets[group+1]; ++j) {
            const int p = star.patch_ids[j];
            const double conductance = gas_contact_conductance(films.patches[p], tg, ts, films.solid[solid].damage);
            films.conductance[p] = conductance;
            g += conductance;
        }
        const double coefficient = dt / (1. + dt*g/cs);
        star.coefficients[group] = coefficient;
        const double k = coefficient*g;
        total += k; weighted += k*ts;
    }
    total = warp_sum(total); weighted = warp_sum(weighted);
    const double next_temperature = (cg*tg + weighted)/(cg+total);
    double heat = 0.;
    for (int group = star.offsets[id]+lane; group < star.offsets[id+1]; group += 32) {
        const int solid = star.solids[group];
        const double delta = star.coefficients[group] * (next_temperature-work[solid].x[0]);
        double q = 0.;
        for (int j = star.patch_offsets[group]; j < star.patch_offsets[group+1]; ++j) {
            const int p = star.patch_ids[j];
            const double value = films.conductance[p]*delta;
            films.heat[p] += value; q += value;
        }
        work[solid].x[0] += q/films.capacity[solid];
        heat += q;
    }
    heat = warp_sum(heat);
    if (lane == 0) gas.energy -= heat;
}
__device__ inline bool colored_mix_snapshot(cooperative_groups::grid_group grid, int tid, int stride,
        kg::Node* nodes, const kg::Settings& settings,
        const GasModel& model, double dt, MixSolveState* work, Control* control, double* shared,
        int* error, const GasFilmView& films) {
    const bool joint = model.joint_gas_surface_mixing && films.patches;
    if (joint && films.stars.colors == 0) {
        if (tid == 0) *error = 40; // invalid local contact topology; never silently drop heat
        grid.sync(); return false;
    }
    if (tid == 0) {
        control->mixing_solid_entropy = 0.;
        control->mixing_iterations = 0; // no Krylov iterations in the MC backend
        control->mixing_residual = control->mixing_raw_residual = 0.;
    }
    if (joint)
        for (int v = tid; v < films.solid_count; v += stride) {
            double q = 0.;
            for (int j = films.solid_offsets[v]; j < films.solid_offsets[v+1]; ++j)
                q += films.heat[films.solid_ids[j]];
            work[v].origin[0] = work[v].x[0] = films.solid[v].temperature_k + q / films.capacity[v];
        }
    grid.sync();
    // Finite surface stars only. Gas counterexchange is fused into the single
    // Kawasaki pair traversal, so it is never repeated or double-counted here.
    const int warps_per_block = int(blockDim.x) / 32;
    for (int pass = 0; pass < 2; ++pass) {
        if (joint)
            for (int k = 0; k < films.stars.colors;) {
                const int color = pass ? films.stars.colors - 1 - k : k;
                // Consecutive sparse matchings fit in one block. Preserve the
                // exact color order while replacing per-color grid barriers
                // with block barriers (single-voxel walls/heaters create long tails).
                if (films.stars.color_offsets[color + 1] - films.stars.color_offsets[color] <= warps_per_block) {
                    int end = k + 1;
                    while (end < films.stars.colors) {
                        const int c = pass ? films.stars.colors - 1 - end : end;
                        if (films.stars.color_offsets[c + 1] - films.stars.color_offsets[c] > warps_per_block)
                            break;
                        ++end;
                    }
                    if (blockIdx.x == 0) {
                        const int warp = int(threadIdx.x) / 32;
                        for (int at = k; at < end; ++at) {
                            const int c = pass ? films.stars.colors - 1 - at : at;
                            const int j = films.stars.color_offsets[c] + warp;
                            if (j < films.stars.color_offsets[c + 1])
                                film_star(films.stars.color_ids[j], nodes, settings, films, work, dt / 2.);
                            __syncthreads();
                        }
                    }
                    grid.sync();
                    k = end;
                    continue;
                }
                for (int j = films.stars.color_offsets[color] + tid / 32;
                     j < films.stars.color_offsets[color + 1]; j += stride / 32)
                    film_star(films.stars.color_ids[j], nodes, settings, films, work, dt / 2.);
                grid.sync();
                ++k;
            }
    }
    if (joint) {
        double entropy = 0.;
        for (int v = tid; v < films.solid_count; v += stride)
            entropy += films.capacity[v] * log(work[v].x[0] / work[v].origin[0]);
        const double total = average_reduce_sum(grid, entropy, shared, control);
        if (tid == 0) control->mixing_solid_entropy = total;
    }
    grid.sync();
    return true;
}
} // namespace battery::batched_gas
