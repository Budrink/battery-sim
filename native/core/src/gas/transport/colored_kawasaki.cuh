#pragma once
#include "gas_direction_memory.cuh"
#include "kawasaki_connectivity.cuh"
#include "../mixing/local_pair_mixing.cuh"
#include "battery_native/gas/transport/sweep_budget.hpp"
#include "battery_native/gas/transport/statistical_maps.hpp"

namespace battery::batched_gas {

// Geometry is fixed during a transport window. Compute this once outside the
// register-heavy cooperative solver, not by rescanning every map at a barrier.
static __global__ void mark_open_maps(int colors, const int* offsets, const int* ids,
                                      const kg::Edge* edges, const GasChannelState* channels, int* active) {
    const int c = blockIdx.x;
    if (c >= colors) return;
    bool open = false;
    for (int j = offsets[c] + threadIdx.x; j < offsets[c + 1]; j += blockDim.x) {
        const int e = ids[j];
        open |= channels[e].open && channels[e].effective_area_m2 > 0. && edges[e].cd > 0.;
    }
    const int any = __syncthreads_or(open);
    if (threadIdx.x == 0) active[c] = any;
}

// One proposal per selected pair visit, never a local event loop. Closed edges
// also advance their visit counters. Statistical map epochs are stored separately.
// Keep thread-local diagnostic clocks in the caller's frame as well as global
// production clocks. NVCC's out-of-line clone otherwise generates an invalid
// local-memory access for the counter update in the equilibrium stress test.
__device__ __forceinline__ void colored_pair(int e, kg::Node* nodes, const kg::Edge& topology,
                                    GasChannelState& channel, kg::Clock& clock, const kg::Settings& settings,
                                    const GasModel& model, double dt, double duration, Proposal& accumulated,
                                    const gas_direction::Direction* directions, gas_direction::Memory* memory,
                                    const gas_direction::Arrival* arrivals,
                                    unsigned long long* saturated_visits = nullptr,
                                    const kg::FlowConstants* constants = nullptr,
                                    bool apply_mixing = true) {
    auto edge = topology;
    edge.area = channel.open ? channel.effective_area_m2 : 0.;
    auto& a = nodes[edge.a];
    auto& b = nodes[edge.b];
    const gas_direction::Arrival empty{};
    const auto connection = [&](double horizon) {
        return kawasaki_connection(a, b, edge, settings, model, horizon, memory ? directions + e : nullptr,
                                   memory ? memory + e : nullptr, memory ? arrivals[edge.a] : empty,
                                   memory ? arrivals[edge.b] : empty, constants);
    };
    // Mechanical predictor evolves the CONNECTION, not the proposed packet.
    const auto link = connection(dt);
    const auto seed = kg::mix(model.kawasaki_seed);
    const auto draw = clock.batches++;
    const double momentum_target = memory ? link.momentum_flow : 0.;
    const auto& sampling = link.s; // support and accepted moment already matched
    if (saturated_visits && directed_kawasaki::time_saturated(sampling, dt))
        atomicAdd(saturated_visits, 1ULL);
    if (link.s.attempt_rate > 0.) {
        const bool forward = kg::uniform(seed, e, draw, 1) < .5;
        auto& donor = forward ? a : b;
        auto& receiver = forward ? b : a;
        const double fraction = forward ? sampling.fraction_ab : sampling.fraction_ba;
        const double mass = donor.mass * fraction * kg::uniform(seed, e, draw, 2);
        const double probability = directed_kawasaki::visit_probability(sampling, forward, dt);
        const auto before = donor;
        const double f = mass / before.mass;
        // Acceptance already evaluates the conservative enthalpy. Reuse it in
        // the ledger instead of doing log1p/expm1 twice for the same parcel.
        // A rejected clock visit needs no enthalpy evaluation at all.
        double energy = 0.;
        if (kg::uniform(seed, e, draw, 3) < probability &&
            accept_kawasaki_parcel(donor, receiver, mass, settings, kg::uniform(seed, e, draw, 4), &energy)) {
            const double sign = forward ? 1. : -1.;
            accumulated.mass += mass;
            accumulated.signed_face_mass += sign * mass;
            accumulated.sweep_face_mass += sign * mass;
            accumulated.rate += mass / dt;
            channel.mass_flow_kg_s += sign * mass / duration;
            channel.transferred_kg += sign * mass;
            channel.transferred_energy_j +=
                sign * (energy - mass * settings.cv * model.reference_temperature_k);
            channel.transferred_chemical_j += sign * before.chemical * f;
            channel.transferred_oxidizer_kg += sign * before.oxidizer * f;
            channel.transferred_vapor_kg += sign * before.vapor * f;
            channel.transferred_latent_j += sign * before.latent * f;
            ++clock.events;
        } else
            ++clock.limited_batches;
    }
    if (memory)
        settle_kawasaki_momentum(a, b, memory[e], directions[e], edge, settings, momentum_target);
    // Entrainment is driven by the conditional MEAN mechanical flux already
    // computed for S_ij, with the SAME one-visit clock as the parcel. An
    // accepted thermal MC parcel is not a resolved jet:
    // abs(parcel)/dt rectifies equilibrium noise into extra mixing and counts
    // stochastic transport twice. Molecular/thermal counterexchange remains
    // independent and is evaluated by local_pair_mixing as before.
    if (model.mixing_diffusivity_m2_s > 0. || model.mixing_flow_fraction > 0.) {
        const double flow = directed_kawasaki::represented_mean_flow(link.s, dt, link.momentum_flow);
        if (apply_mixing)
            local_pair_mixing(a, b, edge, channel, settings, model, dt, flow);
        else
            accumulated.entrainment_flow_integral += fabs(flow) * dt;
    }
}

// Fisher-Yates on scratch storage, independent of thread scheduling. RNG domain
// differs from parcel draws; retry/restart reproduces the same map permutation.
__host__ __device__ inline void shuffle_kawasaki_maps(int* order, int count,
                                                     unsigned long long seed,
                                                     unsigned long long epoch) {
    for (int i = 0; i < count; ++i) order[i] = i;
    for (int i = count - 1; i > 0; --i) {
        const int j = static_cast<int>(kg::uniform(kg::mix(seed ^ 0x6d617073ULL), i, epoch, 0) * (i + 1));
        const int tmp = order[i];
        order[i] = order[j];
        order[j] = tmp;
    }
}

__device__ inline void colored_transport_base(cooperative_groups::grid_group grid, int tid, int stride, int count,
                                         int edge_count, int colors, const int* color_offsets,
                                         const int* color_edges, const int* offsets, const int* incidence,
                                         const kg::Edge* edges, const kg::Node* current, kg::Node* next,
                                         Proposal* proposals, GasChannelState* channels, kg::Clock* clocks,
                                         const kg::Settings& settings, const GasModel& model, double dt,
                                         double duration, const gas_direction::Direction* directions,
                                         gas_direction::Memory* memory, gas_direction::Arrival* arrivals,
                                         int* map_order, unsigned long long* saturated_visits,
                                         const int* active_maps = nullptr, Control* control = nullptr,
                                         gas_sampling::StatisticalMaps bank = {}) {
    const auto constants = kg::flow_constants(settings);
    for (int i = tid; i < count; i += stride)
        next[i] = current[i];
    for (int e = tid; e < edge_count; e += stride)
        proposals[e] = {};
    grid.sync();
    if (memory)
        gather_momentum(grid, tid, stride, count, offsets, incidence, edges, next, channels, directions,
                        memory, arrivals);
    unsigned sweeps = 1;
    if (control && model.kawasaki_max_transport_sweeps > 1) {
        if (tid == 0) control->mc_window_sweeps = 1;
        grid.sync();
        for (int e = tid; e < edge_count; e += stride) {
            auto edge = edges[e];
            edge.area = channels[e].open ? channels[e].effective_area_m2 : 0.;
            if (!(edge.area > 0. && edge.cd > 0.)) continue;
            const gas_direction::Arrival empty{};
            const auto link = kawasaki_connection(next[edge.a], next[edge.b], edge, settings, model, dt,
                memory ? directions+e : nullptr, memory ? memory+e : nullptr,
                memory ? arrivals[edge.a] : empty, memory ? arrivals[edge.b] : empty, &constants, 0.);
            atomicMax(&control->mc_window_sweeps, gas_sampling::requested_sweeps(link.s.attempt_rate,
                bank.enabled()?bank.exposure(dt):dt));
        }
        grid.sync();
        const unsigned requested = control->mc_window_sweeps;
        sweeps = min(requested, static_cast<unsigned>(model.kawasaki_max_transport_sweeps));
        if (tid == 0) control->mc_requested_sweeps = max(control->mc_requested_sweeps, requested);
    }
    if (control && tid == 0) control->mc_transport_sweeps += sweeps;
    const double substep = dt / sweeps;
    const bool statistical=bank.enabled();
    const double pair_interval=statistical?bank.exposure(substep):substep;
    for (unsigned pass = 0; pass < sweeps; ++pass) {
        if (tid == 0 && colors > 0) {
            if(statistical)gas_sampling::draw_maps(map_order,bank.draws,bank.count,
                                                  model.kawasaki_seed,(*bank.epoch)++);
            else shuffle_kawasaki_maps(map_order, colors, model.kawasaki_seed, clocks[0].batches);
        }
        for (int e = tid; e < edge_count; e += stride)
            proposals[e].sweep_face_mass = 0.;
        grid.sync();
        // Closed pairs still advance their RNG visit clocks. Shuffle above
        // uses the pre-sweep epoch, independently of active-map optimization.
        if (active_maps && !memory && !statistical)
            for (int e = tid; e < edge_count; e += stride)
                if (!channels[e].open || !(channels[e].effective_area_m2 > 0.) || !(edges[e].cd > 0.))
                    ++clocks[e].batches;
        if (memory && pass > 0)
            gather_momentum(grid, tid, stride, count, offsets, incidence, edges, next, channels, directions,
                            memory, arrivals);
        // Statistical mode draws maps without requiring edge coverage. Legacy
        // mode visits each matching once. Pairs finish before the next map;
        // later maps see updated inventories, allowing A -> B -> C propagation.
        for (int k = 0; k < (statistical?bank.draws:colors); ++k) {
            const int color = map_order[k];
            if (!statistical && active_maps && !memory && !active_maps[color]) continue;
            const int* starts=statistical?bank.offsets:color_offsets;
            const int* ids=statistical?bank.edges:color_edges;
            for (int j = starts[color] + tid; j < starts[color + 1]; j += stride) {
                const int e = ids[j];
                if (!statistical && active_maps && !memory &&
                    (!channels[e].open || !(channels[e].effective_area_m2 > 0.) || !(edges[e].cd > 0.))) continue;
                // A blocked selected pair remains a null proposal. Never draw
                // a replacement from the currently open neighbours.
                colored_pair(e, next, edges[e], channels[e], clocks[e], settings, model, pair_interval,
                             duration, proposals[e], directions, memory, arrivals, saturated_visits, &constants,
                             sweeps == 1 && !statistical);
            }
            grid.sync();
        }
        if (memory)
            for (int e = tid; e < edge_count; e += stride)
                memory[e].face_flow_kg_s = proposals[e].sweep_face_mass / substep;
        grid.sync();
    }
    // Mixing is a separate operator: once over the WHOLE interval, with the
    // integrated conditional mechanical flow, not repeated with every trial.
    if ((sweeps > 1 || statistical) && (model.mixing_diffusivity_m2_s > 0. || model.mixing_flow_fraction > 0.)) {
        // Molecular exchange remains one physical operator over dt. Do not
        // multiply it by random visits or the number of stored maps.
        if(statistical) {
            if(tid==0)shuffle_kawasaki_maps(map_order,colors,model.kawasaki_seed^0x6d6978696e67ULL,*bank.epoch);
            grid.sync();
        }
        for (int k = 0; k < colors; ++k) {
            const int color = map_order[k];
            for (int j = color_offsets[color] + tid; j < color_offsets[color+1]; j += stride) {
                const int e = color_edges[j]; auto edge = edges[e];
                edge.area = channels[e].open ? channels[e].effective_area_m2 : 0.;
                if (!(edge.area > 0. && edge.cd > 0.)) continue;
                local_pair_mixing(next[edge.a], next[edge.b], edge, channels[e], settings, model, dt,
                    proposals[e].entrainment_flow_integral / dt);
            }
            grid.sync();
        }
    }
    for (int e = tid; e < edge_count; e += stride) {
        if (memory) memory[e].face_flow_kg_s = proposals[e].signed_face_mass / dt;
        proposals[e].rate = proposals[e].mass / dt;
    }
    grid.sync();
}

} // namespace battery::batched_gas

#include "gas_regions.cuh"
namespace battery::batched_gas {
__device__ inline void colored_transport(cooperative_groups::grid_group grid, int tid, int stride, int count,
                                         int edge_count, int colors, const int* color_offsets,
                                         const int* color_edges, const int* offsets, const int* incidence,
                                         const kg::Edge* edges, const kg::Node* current, kg::Node* next,
                                         Proposal* proposals, GasChannelState* channels, kg::Clock* clocks,
                                         const kg::Settings& settings, const GasModel& model, double dt,
                                         double duration, const gas_direction::Direction* directions,
                                         gas_direction::Memory* memory, gas_direction::Arrival* arrivals,
                                         int* map_order, unsigned long long* saturated_visits,
                                         const int* active_maps = nullptr, Control* control = nullptr,
                                         gas_sampling::StatisticalMaps bank = {}, RegionView regions = {}, int* error = nullptr) {
 if(regions.count){
  if(tid==0)*regions.active_regions=0;
  grid.sync();
  for(int g=tid;g<regions.count;g+=stride){
   plan_region(g,regions,current,edges,channels,offsets,incidence,settings,dt);
   if(regions.plans[g].merged&&regions.offsets[g+1]-regions.offsets[g]>1)atomicAdd(regions.active_regions,1);
  }
  grid.sync();
  if(*regions.active_regions||regions.finite_stages>0){regional_transport(grid,tid,stride,count,edge_count,colors,color_offsets,color_edges,offsets,incidence,edges,current,next,proposals,channels,clocks,settings,model,dt,duration,map_order,saturated_visits,control,regions,error);return;}
 }
 colored_transport_base(grid,tid,stride,count,edge_count,colors,color_offsets,color_edges,offsets,incidence,edges,current,next,proposals,channels,clocks,settings,model,dt,duration,directions,memory,arrivals,map_order,saturated_visits,active_maps,control,bank);
}
}
