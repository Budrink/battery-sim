#pragma once
#include "../transport/gas_device_context.cuh"
#include "../transport/averaged_gas.cuh"

namespace battery::batched_gas {
// Whole-graph backward Euler: counterexchange and optional finite surface heat.
// Edge weights remain evaluations of the existing directed S laws.
struct MixSolveState {
    double x[5]{}, origin[5]{}, r[5]{}, d[5]{}, ad[5]{};
    double mobile = 0., thermal = 0., sum = 0., film_sum = 0.;
    double reduced_diagonal = 0.;
    double inverse_diagonal[2]{}, inverse_tolerance[2]{};
    struct Enthalpy {
        double rhs = 0., diagonal = 0., r = 0., shadow = 0., p = 0., v = 0., s = 0., t = 0., z = 0.;
    } h;
};
// PCG already reduces r.M^-1.r each iteration. Carry the convergence norm
// alongside it, instead of waiting for an arbitrary eight-iteration boundary.
// This is only a candidate stop: the full b-Ax and conservative positivity
// checks below remain mandatory, at the SAME tolerances.
struct MixNorm { double dot, maximum; };
__device__ inline MixNorm mix_reduce_norm(cooperative_groups::grid_group grid, double dot,
                                          double maximum, double* shared, Control* control) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int shift = 16; shift; shift /= 2) {
        dot += __shfl_down_sync(0xffffffff, dot, shift);
        maximum = fmax(maximum, __shfl_down_sync(0xffffffff, maximum, shift));
    }
    if (lane == 0) { shared[2 * warp] = dot; shared[2 * warp + 1] = maximum; }
    __syncthreads();
    if (threadIdx.x == 0) {
        double sum = 0., high = 0.;
        for (int w = 0; w < int(blockDim.x) / 32; ++w) {
            sum += shared[2*w]; high = fmax(high, shared[2*w+1]);
        }
        control->pressure_gap_by_block[blockIdx.x] = sum;
        control->entropy_by_block[blockIdx.x] = high;
    }
    grid.sync();
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        double sum = 0., high = 0.;
        for (int b = 0; b < int(gridDim.x); ++b) {
            sum += control->pressure_gap_by_block[b]; high = fmax(high, control->entropy_by_block[b]);
        }
        control->reduction_result = sum; control->reduction_maximum = high;
    }
    grid.sync();
    const MixNorm result{control->reduction_result, control->reduction_maximum};
    grid.sync();
    return result;
}
__device__ inline double mix_capacity(const MixSolveState& v, int f) {
    return f == 0 ? v.thermal : v.mobile;
}
__device__ inline double mix_diagonal(const MixSolveState& v, int f) {
    if (f == 0 && v.reduced_diagonal > 0.)
        return v.reduced_diagonal;
    return mix_capacity(v, f) + v.sum + (f == 0 ? v.film_sum : 0.);
}
__device__ inline double mix_precondition(const MixSolveState& v, int f, double r) {
    const double inverse = v.inverse_diagonal[f == 0 ? 0 : 1];
    return inverse > 0. ? r * inverse : r / mix_diagonal(v, f);
}
__device__ inline double mix_scale(int f) {
    return f == 0 ? 1000. : ((f == 1 || f == 4) ? 1e6 : 1.);
}
__device__ inline double mix_tolerance(const GasModel& m, int f) {
    return f == 0 ? m.implicit_temperature_tolerance_k / 1000. : m.implicit_tracer_relative_tolerance;
}
__device__ inline double mix_scaled_residual(const MixSolveState& v, int f, double r, const GasModel& m) {
    const double inverse = v.inverse_tolerance[f == 0 ? 0 : 1];
    return inverse > 0. ? fabs(r) * inverse : fabs(r) / (mix_capacity(v, f) * mix_tolerance(m, f));
}
__device__ inline double mix_payload(const kg::Node& n, const kg::Settings& s, int f) {
    if (f == 0)
        return kg::temperature(n, s) / mix_scale(f);
    return (f == 1   ? n.chemical
            : f == 2 ? n.oxidizer
            : f == 3 ? n.vapor
                     : n.latent) /
           (n.mass * mix_scale(f));
}
// The same SPD operator evaluates residuals and search directions.
template <bool direction, bool thermal_only = false>
__device__ inline void mix_products(int i, int gas_count, const MixSolveState* work, const int* offsets,
                                    const int* incidence, const kg::Edge* edges, const Proposal* flux,
                                    const GasFilmView& films, double film_weight, double result[5]) {
    const auto& own = direction ? work[i].d : work[i].x;
    constexpr int nf = thermal_only ? 1 : 5;
    for (int f = 0; f < nf; ++f)
        result[f] = mix_capacity(work[i], f) * own[f];
    if (i < gas_count) {
        for (int j = offsets[i]; j < offsets[i + 1]; ++j) {
            const int e = incidence[j];
            const auto& edge = edges[e];
            const int other = edge.a == i ? edge.b : edge.a;
            const auto& neighbour = direction ? work[other].d : work[other].x;
            const double m = flux[e].mixing.mass_each_way;
            for (int f = 0; f < nf; ++f)
                result[f] += m * (own[f] - neighbour[f]);
        }
        if (direction && film_weight > 0. && films.schur.offsets) {
            result[0] += work[i].film_sum * own[0];
            for (int j = films.schur.offsets[i]; j < films.schur.offsets[i+1]; ++j)
                result[0] -= films.schur.coefficients[j] * work[films.schur.columns[j]].d[0];
        } else if (film_weight > 0.)
            for (int j = films.offsets[i]; j < films.offsets[i + 1]; ++j) {
                const int p = films.ids[j], other = gas_count + films.patches[p].volume;
                result[0] += film_weight * films.conductance[p] *
                             (own[0] - (direction ? work[other].d[0] : work[other].x[0]));
            }
    } else {
        for (int j = films.solid_offsets[i - gas_count]; j < films.solid_offsets[i - gas_count + 1]; ++j) {
            const int p = films.solid_ids[j], other = films.patches[p].compartment;
            result[0] += film_weight * films.conductance[p] *
                         (own[0] - (direction ? work[other].d[0] : work[other].x[0]));
        }
    }
}
#include "implicit_mixing_bounds.cuh"
#include "advective_surface_energy.cuh"
// Long contact rows appear when one gas volume touches many small shell
// sectors. Give those rows a warp instead of making an entire grid wait for
// one thread to visit hundreds of faces. Short rows retain the scalar path.
template <bool direction, bool thermal_only = false>
__device__ inline void mix_products_batch(cooperative_groups::grid_group grid, int tid, int stride,
                                          int gas_count, MixSolveState* work, const int* offsets,
                                          const int* incidence, const kg::Edge* edges, const Proposal* flux,
                                          const GasFilmView& films, double weight) {
    constexpr int nf = thermal_only ? 1 : 5;
    const auto degree = [&](int i) {
        const auto* rows = direction && films.schur.offsets ? films.schur.offsets : films.offsets;
        return offsets[i + 1] - offsets[i] + (weight > 0 ? rows[i + 1] - rows[i] : 0);
    };
    for (int i = tid; i < gas_count; i += stride)
        if (degree(i) <= 32)
            mix_products<direction, thermal_only>(i, gas_count, work, offsets, incidence, edges, flux, films, weight,
                                                  work[i].ad);
    const int lane = threadIdx.x % 32;
    for (int i = tid / 32; i < gas_count; i += stride / 32) {
        if (degree(i) <= 32)
            continue;
        const auto& own = direction ? work[i].d : work[i].x;
        double result[5]{};
        for (int j = offsets[i] + lane; j < offsets[i + 1]; j += 32) {
            const int e = incidence[j], other = edges[e].a == i ? edges[e].b : edges[e].a;
            const auto& neighbour = direction ? work[other].d : work[other].x;
            for (int f = 0; f < nf; ++f)
                result[f] += flux[e].mixing.mass_each_way * (own[f] - neighbour[f]);
        }
        if (direction && weight > 0. && films.schur.offsets) {
            if (lane == 0) result[0] += work[i].film_sum * own[0];
            for (int j = films.schur.offsets[i] + lane; j < films.schur.offsets[i+1]; j += 32)
                result[0] -= films.schur.coefficients[j] * work[films.schur.columns[j]].d[0];
        } else if (weight > 0)
            for (int j = films.offsets[i] + lane; j < films.offsets[i + 1]; j += 32) {
                const int p = films.ids[j], other = gas_count + films.patches[p].volume;
                result[0] += weight * films.conductance[p] *
                             (own[0] - (direction ? work[other].d[0] : work[other].x[0]));
            }
        for (int f = 0; f < nf; ++f) {
            for (int shift = 16; shift; shift /= 2)
                result[f] += __shfl_down_sync(0xffffffff, result[f], shift);
            if (lane == 0)
                work[i].ad[f] = mix_capacity(work[i], f) * own[f] + result[f];
        }
    }
    grid.sync();
}
// Eliminate finite solid temperatures algebraically from the gas/film system.
// Solids have no species unknowns or solid-solid links in THIS operator; those
// links belong to the separate conduction stage. This is an exact Schur
// complement, not an isothermal-wall approximation or a changed time step.
template <bool direction>
__device__ inline void mix_condense_solids(cooperative_groups::grid_group grid, int tid, int stride,
                                           int gas_count, int count, MixSolveState* work,
                                           const GasFilmView& films, double weight) {
    for (int i = gas_count + tid; i < count; i += stride) {
        auto& v = work[i];
        double rhs = direction ? 0. : v.thermal * v.origin[0];
        const int volume = i - gas_count;
        for (int j = films.solid_offsets[volume]; j < films.solid_offsets[volume + 1]; ++j) {
            const int p = films.solid_ids[j], other = films.patches[p].compartment;
            rhs += weight * films.conductance[p] * (direction ? work[other].d[0] : work[other].x[0]);
        }
        (direction ? v.d[0] : v.x[0]) = rhs / (v.thermal + v.film_sum);
    }
    grid.sync();
}
template <bool Colored = false>
__device__ inline bool
implicit_mix_snapshot(cooperative_groups::grid_group grid, int tid, int stride, int gas_count, int edge_count,
                      const int* offsets, const int* incidence, const kg::Edge* edges, kg::Node* nodes,
                      Proposal* flux, GasChannelState* channels, const kg::Settings& settings,
                      const GasModel& model, double dt, MixSolveState* work, Control* control, double* shared,
                      int* error, const GasFilmView& films = {}) {
    const bool joint = model.joint_gas_surface_mixing && films.patches;
    const int count = gas_count + (joint ? films.solid_count : 0);
    const double film_weight = joint ? dt / settings.cv : 0.;
    if (tid == 0)
        control->mixing_solid_entropy = 0.;
    for (int e = tid; e < edge_count; e += stride) {
        auto edge = edges[e];
        edge.area = channels[e].open ? channels[e].effective_area_m2 : 0.;
        flux[e].mixing = {};
        flux[e].mixing.mass_each_way = dt * mixing_conductance(nodes[edge.a], nodes[edge.b], edge, settings,
                                                               model.mixing_diffusivity_m2_s,
                                                               model.mixing_flow_fraction, flux[e].mass / dt);
    }
    for (int i = tid; i < count; i += stride) {
        auto& v = work[i];
        v = {};
        if (i < gas_count) {
            v.mobile = nodes[i].mass;
            v.thermal = v.mobile + nodes[i].solid_capacity / settings.cv;
            for (int f = 0; f < 5; ++f)
                v.x[f] = v.origin[f] = mix_payload(nodes[i], settings, f);
        } else {
            const int volume = i - gas_count;
            double q = 0.;
            for (int j = films.solid_offsets[volume]; j < films.solid_offsets[volume + 1]; ++j)
                q += films.heat[films.solid_ids[j]];
            v.mobile = 1.;
            v.thermal = films.capacity[volume] / settings.cv;
            v.x[0] = v.origin[0] = (films.solid[volume].temperature_k + q / films.capacity[volume]) / 1000.;
        }
    }
    grid.sync();
    if (joint)
        for (int j = tid; j < films.offsets[gas_count]; j += stride) {
            const int p = films.ids[j];
            const auto& patch = films.patches[p];
            films.conductance[p] = gas_contact_conductance(patch, 1000. * work[patch.compartment].origin[0],
                                                           1000. * work[gas_count + patch.volume].origin[0],
                                                           films.solid[patch.volume].damage);
        }
    grid.sync();
    double dot = 0.;
    for (int i = tid; i < count; i += stride) {
        auto& v = work[i];
        if (i < gas_count) {
            for (int j = offsets[i]; j < offsets[i + 1]; ++j)
                v.sum += flux[incidence[j]].mixing.mass_each_way;
            if (joint)
                for (int j = films.offsets[i]; j < films.offsets[i + 1]; ++j)
                    v.film_sum += film_weight * films.conductance[films.ids[j]];
        } else
            for (int j = films.solid_offsets[i - gas_count]; j < films.solid_offsets[i - gas_count + 1]; ++j)
                v.film_sum += film_weight * films.conductance[films.solid_ids[j]];
    }
    grid.sync();
    if (joint && films.schur.offsets) {
        for (int j = tid; j < films.schur.count; j += stride) {
            double coefficient = 0.;
            for (int k = films.schur.term_offsets[j]; k < films.schur.term_offsets[j+1]; ++k) {
                const auto& t = films.schur.terms[k];
                const auto& solid = work[gas_count + t.solid];
                coefficient += (film_weight * films.conductance[t.first]) *
                               (film_weight * films.conductance[t.second]) /
                               (solid.thermal + solid.film_sum);
            }
            films.schur.coefficients[j] = coefficient;
        }
        grid.sync();
    }
    mix_condense_solids<false>(grid, tid, stride, gas_count, count, work, films, film_weight);
    for (int i = tid; i < gas_count; i += stride) {
        auto& v = work[i];
        v.reduced_diagonal = v.thermal + v.sum + v.film_sum;
        if (joint && films.schur.offsets) {
            for (int j = films.schur.offsets[i]; j < films.schur.offsets[i+1]; ++j)
                if (films.schur.columns[j] == i) v.reduced_diagonal -= films.schur.coefficients[j];
        } else if (joint)
            for (int j = films.offsets[i]; j < films.offsets[i + 1]; ++j) {
                const int p = films.ids[j];
                const auto& solid = work[gas_count + films.patches[p].volume];
                const double h = film_weight * films.conductance[p];
                v.reduced_diagonal -= h * h / (solid.thermal + solid.film_sum);
            }
        for (int f = 0; f < 2; ++f) {
            const double diagonal = mix_diagonal(v, f), tolerance = mix_capacity(v, f) * mix_tolerance(model, f);
            v.inverse_diagonal[f] = diagonal > DBL_MIN ? 1. / diagonal : 0.;
            v.inverse_tolerance[f] = tolerance > DBL_MIN ? 1. / tolerance : 0.;
        }
    }
    mix_products_batch<false>(grid, tid, stride, gas_count, work, offsets, incidence, edges, flux, films,
                              film_weight);
    double species_max = 0.;
    for (int i = tid; i < gas_count; i += stride) {
        auto& v = work[i];
        for (int f = 0; f < 5; ++f) {
            v.r[f] = mix_capacity(v, f) * v.origin[f] - v.ad[f];
            v.d[f] = mix_precondition(v, f, v.r[f]);
            dot += v.r[f] * v.d[f];
            if (f > 0) species_max = fmax(species_max, fabs(v.r[f]));
        }
    }
    const auto init_norm = mix_reduce_norm(grid, dot, species_max, shared, control);
    double rho = init_norm.dot, residual = 1e300;
    const bool thermal_only = (init_norm.maximum == 0.);
    const double initial_rho = rho;
    unsigned used = 0;
    double accuracy = 1.;
    bool bounded = false;
    for (int iteration = 0; iteration < 1024 && rho > 1e-290; ++iteration) {
        if (!(joint && films.schur.offsets))
            mix_condense_solids<true>(grid, tid, stride, gas_count, count, work, films, film_weight);
        if (thermal_only)
            mix_products_batch<true, true>(grid, tid, stride, gas_count, work, offsets, incidence, edges, flux, films,
                                           film_weight);
        else
            mix_products_batch<true, false>(grid, tid, stride, gas_count, work, offsets, incidence, edges, flux, films,
                                            film_weight);
        dot = 0.;
        if (thermal_only) {
            for (int i = tid; i < gas_count; i += stride)
                dot += work[i].d[0] * work[i].ad[0];
        } else {
            for (int i = tid; i < gas_count; i += stride) {
                auto& v = work[i];
                for (int f = 0; f < 5; ++f)
                    dot += v.d[f] * v.ad[f];
            }
        }
        const double divisor = average_reduce_sum(grid, dot, shared, control);
        if (!(divisor > 0.))
            break;
        const double alpha = rho / divisor;
        dot = 0.;
        double maximum = 0.;
        if (thermal_only) {
            for (int i = tid; i < gas_count; i += stride) {
                auto& v = work[i];
                v.x[0] += alpha * v.d[0];
                v.r[0] -= alpha * v.ad[0];
                dot += v.r[0] * mix_precondition(v, 0, v.r[0]);
                const double r = mix_scaled_residual(v, 0, v.r[0], model);
                maximum = isfinite(r) ? fmax(maximum, r) : INFINITY;
            }
        } else {
            for (int i = tid; i < gas_count; i += stride) {
                auto& v = work[i];
                for (int f = 0; f < 5; ++f) {
                    v.x[f] += alpha * v.d[f];
                    v.r[f] -= alpha * v.ad[f];
                    dot += v.r[f] * mix_precondition(v, f, v.r[f]);
                    const double r = mix_scaled_residual(v, f, v.r[f], model);
                    maximum = isfinite(r) ? fmax(maximum, r) : INFINITY;
                }
            }
        }
        const auto norm = mix_reduce_norm(grid, dot, maximum, shared, control);
        const double next_rho = norm.dot, beta = next_rho / rho;
        if (thermal_only) {
            for (int i = tid; i < gas_count; i += stride)
                work[i].d[0] = mix_precondition(work[i], 0, work[i].r[0]) + beta * work[i].d[0];
        } else {
            for (int i = tid; i < gas_count; i += stride)
                for (int f = 0; f < 5; ++f)
                    work[i].d[f] = mix_precondition(work[i], f, work[i].r[f]) + beta * work[i].d[f];
        }
        grid.sync();
        rho = next_rho;
        used = iteration + 1;
        if (norm.maximum <= accuracy || rho < initial_rho * 1e-20 || rho < 1e-290) {
            mix_condense_solids<false>(grid, tid, stride, gas_count, count, work, films, film_weight);
            residual = norm.maximum;
            if (residual <= accuracy) {
                // Recursive PCG residuals can drift on near-empty gas volumes.
                // Re-evaluate b-Ax before accepting, then inspect the exact
                // conservative gather, including the untracked inert fraction.
                residual = mix_true_residual(grid, tid, stride, count, gas_count, work, offsets, incidence,
                                             edges, flux, films, film_weight, model, shared, control);
                if (residual <= 1.) {
                    bounded = mix_stage_bounded_flux(grid, tid, stride, count, gas_count, edge_count, work,
                                                     offsets, incidence, edges, nodes, flux, settings, films,
                                                     joint, dt, shared, control);
                    if (bounded)
                        break;
                    accuracy *= .1;
                }
                rho = mix_restart_cg(grid, tid, stride, gas_count, work, shared, control);
            }
        }
    }
    if (!bounded) {
        mix_condense_solids<false>(grid, tid, stride, gas_count, count, work, films, film_weight);
        residual = mix_true_residual(grid, tid, stride, count, gas_count, work, offsets, incidence, edges,
                                     flux, films, film_weight, model, shared, control);
        if (residual <= 1.)
            bounded = mix_stage_bounded_flux(grid, tid, stride, count, gas_count, edge_count, work, offsets,
                                             incidence, edges, nodes, flux, settings, films, joint, dt,
                                             shared, control);
    }
    if (tid == 0) {
        control->mixing_iterations = used;
        control->mixing_residual = residual;
    }
    if (!(residual <= 1.) || !bounded) {
        if (tid == 0)
            *error = residual > 1. ? 25 : 26;
        grid.sync();
        return false;
    }
    // Counterexchange/species have converged. Reconcile sensible enthalpy of
    // the pressure-driven THROUGH-flow with these same films and mixing links.
    // Otherwise film heating is spuriously capped by end-of-step resident gas.
    // The throughflow correction belongs to the simultaneous pressure solve.
    // Kawasaki packets have already crossed and deposited their enthalpy;
    // correcting them again would double-count a fictitious steady flow.
    if (!Colored && joint && model.averaged_network_transport && !model.colored_kawasaki_transport) {
        if (!advective_surface_energy(grid, tid, stride, count, gas_count, edge_count, offsets, incidence,
                                      edges, nodes, flux, settings, model, dt, work, films, control, shared,
                                      error))
            return false;
        if (!mix_stage_bounded_flux(grid, tid, stride, count, gas_count, edge_count, work, offsets, incidence,
                                    edges, nodes, flux, settings, films, joint, dt, shared, control)) {
            if (tid == 0)
                *error = 35;
            grid.sync();
            return false;
        }
    }
    // Publish only the unmodified conservative proposal checked above.
    // Independent positivity shifts/clips of species potentials can conserve
    // global species masses yet violate their shared local mass budget.
    for (int e = tid; e < edge_count; e += stride) {
        const auto& p = flux[e].mixing;
        auto& channel = channels[e];
        channel.mixed_mass_kg += p.mass_each_way;
        channel.transferred_energy_j += p.energy;
        channel.transferred_chemical_j += p.chemical;
        channel.transferred_oxidizer_kg += p.oxidizer;
        channel.transferred_vapor_kg += p.vapor;
        channel.transferred_latent_j += p.latent;
    }
    for (int e = tid; e < edge_count; e += stride) {
        auto& p = flux[e];
        channels[e].transferred_energy_j += (p.donor == edges[e].a ? 1. : -1.) * p.advective_energy_delta;
    }
    grid.sync();
    for (int i = tid; i < gas_count; i += stride) {
        auto n = nodes[i];
        for (int j = offsets[i]; j < offsets[i + 1]; ++j) {
            const int e = incidence[j];
            const auto& p = flux[e].mixing;
            const double sign = edges[e].a == i ? -1. : 1.;
            n.energy += sign * p.energy;
            n.chemical += sign * p.chemical;
            n.oxidizer += sign * p.oxidizer;
            n.vapor += sign * p.vapor;
            n.latent += sign * p.latent;
        }
        for (int j = offsets[i]; j < offsets[i + 1]; ++j) {
            const auto& p = flux[incidence[j]];
            n.energy += (p.donor == i ? -1. : 1.) * p.advective_energy_delta;
        }
        if (joint)
            for (int j = films.offsets[i]; j < films.offsets[i + 1]; ++j) {
                const int p = films.ids[j];
                const double q = dt * films.conductance[p] * 1000. *
                                 (work[i].x[0] - work[gas_count + films.patches[p].volume].x[0]);
                n.energy -= q;
                films.heat[p] += q;
            }
        nodes[i] = n;
    }
    if (joint) {
        double entropy = 0.;
        for (int v = tid; v < films.solid_count; v += stride) {
            double q = 0.;
            for (int j = films.solid_offsets[v]; j < films.solid_offsets[v + 1]; ++j) {
                const int p = films.solid_ids[j];
                q += dt * films.conductance[p] * 1000. *
                     (work[films.patches[p].compartment].x[0] - work[gas_count + v].x[0]);
            }
            const double t = work[gas_count + v].origin[0] * 1000.;
            entropy += films.capacity[v] * log1p(q / (films.capacity[v] * t));
        }
        const double total = average_reduce_sum(grid, entropy, shared, control);
        if (tid == 0)
            control->mixing_solid_entropy = total;
    }
    grid.sync();
    return true;
}

} // namespace battery::batched_gas
