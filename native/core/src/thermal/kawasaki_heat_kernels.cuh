// Each color owns disjoint thermal endpoints. Isothermal objects are a single
// endpoint even when the mesh contains multiple volumes for their surfaces.
struct HeatEndpoint {
    int begin, end;
    double reference_capacity;
};
__device__ double heat_capacity(const HeatEndpoint& node, const DeviceVolume* volumes,
                                const Material* materials, const ThermalState* state) {
    const auto& s = state[node.begin];
    const auto& v = volumes[node.begin];
    const auto& m = materials[v.object];
    if (m.isothermal)
        return node.reference_capacity;
    return m.conversion.enabled
               ? conversion_capacity(m.conversion, s, v.capacity_j_per_k, v.capacity_j_per_k / m.capacity)
               : v.capacity_j_per_k * capacity_factor(m.capacity_law, s.temperature_k, s.damage);
}
__device__ double heat_delta(const HeatEndpoint& node, const DeviceVolume* volumes, const Material* materials,
                             const ThermalState* state, double temperature, double capacity) {
    const auto& s = state[node.begin];
    const auto& v = volumes[node.begin];
    const auto& m = materials[v.object];
    if (!m.isothermal && !m.conversion.enabled && m.capacity_law.factor.count)
        return thermal_energy(m.capacity_law, v.capacity_j_per_k, temperature, s.damage) - s.stored_energy_j;
    return capacity * (temperature - s.temperature_k);
}
__device__ void add_pair_heat(const HeatEndpoint& node, const DeviceVolume* volumes,
                              const Material* materials, ThermalState* state, double heat, bool boundary,
                              double capacity) {
    if (heat == 0.) return;
    for (int i = node.begin; i < node.end; ++i) {
        const auto& v = volumes[i];
        const auto& m = materials[v.object];
        const double q = heat * v.capacity_j_per_k / node.reference_capacity;
        auto& s = state[i];
        s.stored_energy_j += q;
        if (boundary)
            s.boundary_energy_out_j -= q;
        if (!m.conversion.enabled && !m.capacity_law.factor.count)
            s.temperature_k = s.stored_energy_j / v.capacity_j_per_k;
        // Composition is frozen throughout this conduction sweep. Later pairs
        // need the updated T, not repeatedly recomputed Arrhenius diagnostics.
        if (m.conversion.enabled && !m.isothermal) {
            const double tref = m.gas_model.reference_temperature_k;
            s.temperature_k = tref + (s.stored_energy_j - v.capacity_j_per_k * tref) /
                                         (capacity * v.capacity_j_per_k / node.reference_capacity);
        } else {
            close_thermal_temperature(m, v, s);
        }
    }
}
__device__ void heat_pair(int id, const DeviceLink* links, const HeatEndpoint* endpoints, const int* node_ids,
                          const DeviceVolume* volumes, const Material* materials, ThermalState* state,
                          const InterfaceState* edges, const double* step, double time,
                          const int* profile_offsets, const ProfilePoint* profile_points, std::uint64_t seed,
                          std::uint64_t sequence, int pass, double speed, int substeps, int substep,
                          bool stochastic) {
    const auto& link = links[id];
    const auto a = endpoints[node_ids[link.a]];
    const auto b = link.b >= 0 ? endpoints[node_ids[link.b]] : HeatEndpoint{};
    const double interval = *step / substeps;
    const double ta = state[a.begin].temperature_k;
    const double tb = link.b >= 0 ? state[b.begin].temperature_k
                                  : boundary_temperature(link, time + (substep + .5) * interval,
                                                         profile_offsets, profile_points);
    if (ta == tb || !(edges[id].conductance_w_per_k > 0))
        return;
    const double ca = heat_capacity(a, volumes, materials, state);
    const double cb = link.b >= 0 ? heat_capacity(b, volumes, materials, state) : 0.;
    double eq = link.b >= 0 ? ta + (tb - ta) * cb / (ca + cb) : tb;
    const auto& ma = materials[volumes[a.begin].object];
    const bool nonlinear_a = !ma.isothermal && !ma.conversion.enabled && ma.capacity_law.factor.count;
    const bool nonlinear_b = link.b >= 0 && !materials[volumes[b.begin].object].isothermal &&
                             !materials[volumes[b.begin].object].conversion.enabled &&
                             materials[volumes[b.begin].object].capacity_law.factor.count;
    if (link.b >= 0 && (nonlinear_a || nonlinear_b)) {
        double lo = fmin(ta, tb), hi = fmax(ta, tb);
        for (int k = 0; k < 40; ++k) {
            const double mid = .5 * (lo + hi);
            const double residual =
                heat_delta(a, volumes, materials, state, mid, ca) + heat_delta(b, volumes, materials, state, mid, cb);
            if (residual > 0)
                hi = mid;
            else
                lo = mid;
        }
        eq = .5 * (lo + hi);
    }
    double cap = fabs(heat_delta(a, volumes, materials, state, eq, ca));
    if (link.b >= 0)
        cap = fmin(cap, fabs(heat_delta(b, volumes, materials, state, eq, cb)));
    const double mean = mc_heat::mean_energy(edges[id].conductance_w_per_k, tb - ta, cap, .5 * interval);
    const int draw = 4 * substep + 2 * pass;
    const double magnitude = stochastic
                                 ? mc_heat::sample(mean, cap, mc_heat::uniform(seed, sequence, id, draw),
                                                   mc_heat::uniform(seed, sequence, id, draw + 1))
                                 : mean;
    const double q = copysign(magnitude, tb - ta);
    add_pair_heat(a, volumes, materials, state, q, link.b < 0, ca);
    if (link.b >= 0)
        add_pair_heat(b, volumes, materials, state, -q, false, cb);
}

struct HeatSweep {
    int colors;
    int node_count;
    const int* offsets;
    const int* ids;
    const DeviceLink* links;
    const HeatEndpoint* endpoints;
    const int* node_ids;
    const DeviceVolume* volumes;
    const Material* materials;
    ThermalState* state;
    const InterfaceState* edges;
    const double* step;
    DeviceScalar time;
    const int* profile_offsets;
    const ProfilePoint* profile_points;
    std::uint64_t seed;
    DeviceValue<std::uint64_t> sequence;
    double speed;
    int substeps, substep;
    bool stochastic;
    double thermal_step_limit;
};
__device__ void heat_sweep_pair(const HeatSweep& s, int j, int pass, int substeps, int substep) {
    heat_pair(s.ids[j], s.links, s.endpoints, s.node_ids, s.volumes, s.materials, s.state, s.edges, s.step,
              s.time, s.profile_offsets, s.profile_points, s.seed, s.sequence, pass, s.speed, substeps,
              substep, s.stochastic);
}
__global__ void heat_color_kernel(HeatSweep s, int begin, int end, int pass) {
    const int j = begin + blockIdx.x * blockDim.x + threadIdx.x;
    if (j < end)
        heat_sweep_pair(s, j, pass, s.substeps, s.substep);
}
__device__ void refresh_heat_nodes(const HeatSweep& s, int tid, int stride) {
    for (int n = tid; n < s.node_count; n += stride)
        for (int i = s.endpoints[n].begin; i < s.endpoints[n].end; ++i)
            close_thermal_state(s.materials[s.volumes[i].object], s.volumes[i], s.state[i], s.speed);
}
__global__ void heat_refresh_kernel(const __grid_constant__ HeatSweep s) {
    refresh_heat_nodes(s, blockIdx.x * blockDim.x + threadIdx.x, blockDim.x * gridDim.x);
}
__global__ void heat_sweep_kernel(const __grid_constant__ HeatSweep s) {
    const auto grid = cooperative_groups::this_grid();
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    const int total_substeps = s.thermal_step_limit > 0.
        ? max(1, int(ceil(*s.step / s.thermal_step_limit)))
        : s.substeps;
    const int start_substep = s.thermal_step_limit > 0. ? 0 : s.substep;
    const int end_substep = s.thermal_step_limit > 0. ? total_substeps : s.substep + 1;
    for (int sub = start_substep; sub < end_substep; ++sub) {
        for (int pass = 0; pass < 2; ++pass)
            for (int k = 0; k < s.colors;) {
                const int color = pass ? s.colors - 1 - k : k;
                // Small consecutive matchings need only one block. Preserve the
                // exact color/pair order, but don't wake the entire grid at every
                // mostly-empty matching (case/heater hubs create long tails).
                if (s.offsets[color + 1] - s.offsets[color] <= int(blockDim.x)) {
                    int end = k + 1;
                    while (end < s.colors) {
                        const int c = pass ? s.colors - 1 - end : end;
                        if (s.offsets[c + 1] - s.offsets[c] > int(blockDim.x)) break;
                        ++end;
                    }
                    if (blockIdx.x == 0)
                        for (int at = k; at < end; ++at) {
                            const int c = pass ? s.colors - 1 - at : at;
                            const int j = s.offsets[c] + threadIdx.x;
                            if (j < s.offsets[c + 1]) heat_sweep_pair(s, j, pass, total_substeps, sub);
                            __syncthreads();
                        }
                    grid.sync();
                    k = end;
                    continue;
                }
                for (int j = s.offsets[color] + tid; j < s.offsets[color + 1]; j += stride)
                    heat_sweep_pair(s, j, pass, total_substeps, sub);
                grid.sync();
                ++k;
            }
    }
    refresh_heat_nodes(s, tid, stride);
}
