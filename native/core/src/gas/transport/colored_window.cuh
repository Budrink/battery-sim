// Included inside batched_gas after the general integrator. Same operators and
// physical window; separate kernels avoid keeping chemistry, MC and PCG live
// in one register-heavy kernel. A device-side predicate falls back unchanged
// when reactions require subdivision. No host roundtrip or new approximation.
struct ColoredWindow {
    int nodes, edges, colors;
    const int *offsets, *incidence, *color_offsets, *color_edges;
    const kg::Edge* topology;
    kg::Node *initial, *next;
    Proposal* proposals;
    kg::Clock* clocks;
    GasChannelState* channels;
    kg::Settings settings;
    GasModel model;
    DeviceScalar dt;
    int* error;
    Control* control;
    GasCombustionView combustion;
    MixSolveState* work;
    const gas_direction::Direction* directions;
    gas_direction::Memory* memory;
    gas_direction::Arrival* arrivals;
    int* order;
    const int* active_maps;
    gas_sampling::StatisticalMaps bank;
    RegionView regions{};
};
static __global__ void window_prepare(const __grid_constant__ ColoredWindow w) {
    const auto grid=cooperative_groups::this_grid();
    const int tid=blockIdx.x*blockDim.x+threadIdx.x, stride=gridDim.x*blockDim.x;
    __shared__ double shared[256];
    double limit=1e300;
    if(w.combustion.enabled)
        for(int i=tid;i<w.nodes;i+=stride)
            limit=fmin(limit,neighbourhood_reaction_step(i,w.initial,w.combustion.laws[i],w.settings,
                w.topology,w.channels,w.offsets,w.incidence,w.model,w.combustion.laws,w.dt,w.combustion.films));
    limit=average_reduce_min(grid,limit,shared,w.control);
    const bool ready=double(w.dt)<=w.model.coupled_transport_interval_s &&
        mc_reaction_coupling_step(limit,w.dt,w.model.minimum_step_s)>=w.dt;
    if(tid==0) w.control->single_window_prepared=ready;
    grid.sync();
    if(!ready)return;
    if(tid==0) {
        auto& c=*w.control;
        c.last_max_pressure_gap_pa=0.; c.mc_saturated_visits=0; c.max_local_reactor_iterations=0;
        c.mc_transport_sweeps=0; c.mc_requested_sweeps=0;
        c.averaged_pressure_used=0;c.averaged_pressure_residual=0.;c.averaged_nonlinear_used=0;
        c.enthalpy_iterations=c.reactive_iterations=0;c.pressure_pattern_valid=false;
        c.pressure_pattern_attempts=c.pressure_pattern_accepted=0;c.averaged_min_scale=1.;
        c.averaged_windows=c.averaged_limited_windows=c.averaged_entropy_backtracks=0;
        c.reaction_step=limit;c.reaction_intervals=1;c.accepted_reaction_step=w.dt;
    }
    grid.sync();
    if(w.combustion.laws)
        for(int i=tid;i<w.nodes;i+=stride)
            if(!thermal_reaction_stage(i,w.initial[i],w.combustion,w.settings,w.model,w.dt/2.,w.control))
                atomicExch(w.error,19);
}
static __global__ void window_transfer(const __grid_constant__ ColoredWindow w) {
    if(!w.control->single_window_prepared || *w.error)return;
    const auto grid=cooperative_groups::this_grid();
    const int tid=blockIdx.x*blockDim.x+threadIdx.x, stride=gridDim.x*blockDim.x;
    colored_transport(grid,tid,stride,w.nodes,w.edges,w.colors,w.color_offsets,w.color_edges,
        w.offsets,w.incidence,w.topology,w.initial,w.next,w.proposals,w.channels,w.clocks,w.settings,
        w.model,w.dt,w.dt,w.directions,w.memory,w.arrivals,w.order,&w.control->mc_saturated_visits,w.active_maps,w.control,w.bank,w.regions,w.error);
}
static __global__ void window_mixing(const __grid_constant__ ColoredWindow w) {
    if(!w.control->single_window_prepared || *w.error)return;
    const auto grid=cooperative_groups::this_grid();
    const int tid=blockIdx.x*blockDim.x+threadIdx.x, stride=gridDim.x*blockDim.x;
    __shared__ double shared[256];
    if(w.model.mixing_diffusivity_m2_s>0. || w.model.mixing_flow_fraction>0. || w.model.joint_gas_surface_mixing)
        colored_mix_snapshot(grid,tid,stride,w.next,w.settings,w.model,w.dt,w.work,w.control,
            shared,w.error,w.combustion.exchange);
}
static __global__ void window_finish(const __grid_constant__ ColoredWindow w) {
    if(!w.control->single_window_prepared || *w.error)return;
    const auto grid=cooperative_groups::this_grid();
    const int tid=blockIdx.x*blockDim.x+threadIdx.x, stride=gridDim.x*blockDim.x;
    __shared__ double shared[256];
    double entropy=w.model.joint_gas_surface_mixing && tid==0?w.control->mixing_solid_entropy:0.;
    for(int i=tid;i<w.nodes;i+=stride) {
        auto& n=w.next[i];
        if(!(n.mass>0 && n.energy>0 && n.chemical>=0 && n.oxidizer>=0 &&
             n.vapor>=0 && n.vapor<=n.mass+1e-14 && n.latent>=0)) atomicExch(w.error,16);
        entropy+=kg::entropy(n,w.settings)-kg::entropy(w.initial[i],w.settings);
        if(w.combustion.laws && !thermal_reaction_stage(i,n,w.combustion,w.settings,w.model,w.dt/2.,w.control))
            atomicExch(w.error,19);
    }
    // Keep the same entropy audit (MC does not require sample-wise monotonicity).
    average_reduce_sum(grid,entropy,shared,w.control);
    if(*w.error)return;
    for(int i=tid;i<w.nodes;i+=stride)w.initial[i]=w.next[i];
}
