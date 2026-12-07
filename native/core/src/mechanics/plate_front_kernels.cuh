// One worker per physical face. Frozen-pressure event integration is sequential
// only within its small planar graph; faces run in parallel on the same stream.
struct PlateFrontAccess {
    int begin, end;
    const DeviceShellPatch* patches;
    const DeviceChannel* channels;
    const ShellDamageState* damage;
    const GasState* gas;
    double* delta;
    int* order;
    double speed;
    const double* pressure;
    ShellDamageState* clocks = nullptr; // candidate only, accepted with fracture work
    __device__ int size() const {
        return end - begin;
    }
    __device__ double area(int i) const {
        return patches[begin + i].area_m2;
    }
    __device__ double open(int i) const {
        return fmin(1., damage[begin + i].bulk + delta[begin + i]);
    }
    __device__ double weak_fraction(int i) const {
        return patches[begin + i].weak_fraction;
    }
    __device__ double load_ratio(int i) const {
        const int k = begin + i;
        const auto& p = patches[k];
        const auto& c = channels[p.channel];
        // Averaging rejects isolated MC pressure spikes, but stored load cannot
        // keep driving a crack after the actual gas has depressurized.
        const double averaged = shell_pressure_difference(c, gas, pressure);
        const double dp = c.opening.stochastic_front
                              ? fmin(averaged, shell_pressure_difference(c, gas, nullptr)) : averaged;
        const double factor = open(i) < p.weak_fraction ? p.weak_factor : 1.;
        double adjacent = 0.;
        if (c.opening.stochastic_front)
            for (int n : p.neighbors)
                if (n >= 0) adjacent = fmax(adjacent, open(n - begin));
        return dp / (c.threshold * shell_remaining_barrier(damage[k].thermal) * factor *
                     neighbor_barrier(adjacent, c.opening.neighbor_weakening));
    }
    __device__ double rate(int i) const {
        const auto& law = channels[patches[begin + i].channel].opening;
        const double excess = fmax(0., load_ratio(i) - 1.);
        return excess > 0. ? speed * law.area_rate_per_s * pow(excess, law.pressure_exponent) : 0.;
    }
    __device__ bool touches_open(int i) const {
        for (int n : patches[begin + i].neighbors)
            if (n >= 0 && open(n - begin) >= 1.)
                return true;
        return false;
    }
    __device__ void advance(int i, double da, int rank) {
        const int k = begin + i;
        if (order[k] < 0)
            order[k] = rank;
        delta[k] = fmin(1. - damage[k].bulk, delta[k] + da);
    }
    __device__ double fragment(int i) const {
        const auto& law = channels[patches[begin + i].channel].opening;
        const double opened = open(i), weak = weak_fraction(i);
        // Finish the valve/seam before applying the stronger matrix threshold.
        const double target = opened < weak ? weak : 1.;
        return fmin(law.front_fragment_fraction, target - opened);
    }
    __device__ double event_rate(int i) const {
        if (open(i) >= 1.) return 0.;
        return rate(i) * (1. - open(i)) / fragment(i);
    }
    __device__ double threshold(int i) const {
        const int k = begin + i;
        return area_event_exponential(patches[k].random_key, clocks[k].rupture_events, 0);
    }
    __device__ double hazard(int i) const { return clocks[begin + i].failure_hazard; }
    __device__ void add_hazard(int i, double h) { clocks[begin + i].failure_hazard += h; }
    __device__ void fire(int i, int rank) {
        auto& clock = clocks[begin + i];
        clock.failure_hazard = fmax(0., clock.failure_hazard - threshold(i));
        ++clock.rupture_events;
        advance(i, fragment(i), rank);
    }
};
// Evaluate against the actual proposed outer interval, including the step
// floor. This is read-only and shared by host-driven and device-batch paths.
struct FractureLookahead {
    const double* requested;
    const double* hard;
    DeviceScalar cap;
    double floor, speed;
    __device__ double duration() const {
        return floor > 0. ? bounded_time_step(*requested, *hard, cap, floor) : *requested;
    }
};
__global__ void stochastic_fracture_activity_kernel(int count, const DeviceShellPatch* patches,
                                                    const DeviceChannel* channels,
                                                    const ShellDamageState* damage, const GasState* gas,
                                                    const double* pressure, FractureLookahead lookahead, int* active) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= count || patches[k].channel < 0 || damage[k].bulk >= 1.) return;
    const auto& c = channels[patches[k].channel];
    // Pixel-driven faces must not also use the coarse thermal-patch clock.
    if (c.fracture_pixels) return;
    const auto& p = patches[k];
    if (!(c.opening.area_rate_per_s > 0.)) return;
    if (!c.opening.stochastic_front) {
        if (c.opening.deterministic_aperture) {
            const double dp = shell_pressure_difference(c, gas, pressure);
            const double strength = c.threshold * shell_remaining_barrier(damage[k].thermal) *
                                    (damage[k].bulk < p.weak_fraction ? p.weak_factor : 1.);
            if (dp > strength) atomicOr(active, 3);
        }
        return;
    }
    double adjacent = 0.;
    for (int n : p.neighbors)
        if (n >= 0) adjacent = fmax(adjacent, damage[n].bulk);
    const double strength = c.threshold * shell_remaining_barrier(damage[k].thermal) *
        (damage[k].bulk < p.weak_fraction ? p.weak_factor : 1.) *
        neighbor_barrier(adjacent, c.opening.neighbor_weakening);
    const double load = fmin(shell_pressure_difference(c, gas, pressure),
                             shell_pressure_difference(c, gas, nullptr)) / strength;
    if (!(load > 1.)) return;
    atomicOr(active, 2);
    const double opened = damage[k].bulk;
    const double fragment = fmin(c.opening.front_fragment_fraction,
                                (opened < p.weak_fraction ? p.weak_fraction : 1.) - opened);
    const double rate = lookahead.speed * c.opening.area_rate_per_s *
                        pow(load - 1., c.opening.pressure_exponent) * (1. - opened) / fragment;
    if (fracture_event_due(rate, damage[k].failure_hazard,
                          area_event_exponential(p.random_key, damage[k].rupture_events, 0),
                          lookahead.duration()))
        atomicOr(active, 1);
}

__global__ void interval_mass_flow_kernel(int count, const GasChannelState* initial,
                                          GasChannelState* next, DeviceScalar duration_input) {
    const double duration = duration_input;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) next[i].mass_flow_kg_s = (next[i].transferred_kg - initial[i].transferred_kg) / duration;
}
__global__ void plate_front_proposal_kernel(int count, const int* offsets, const DeviceShellPatch* patches,
                                            const DeviceChannel* channels, const ShellDamageState* damage,
                                            const GasState* gas, double* delta, int* order,
                                            const double* step, double speed, const double* pressure,
                                            ShellDamageState* clocks) {
    const int object = blockIdx.x * blockDim.x + threadIdx.x;
    if (object >= count)
        return;
    const int begin = offsets[object], end = offsets[object + 1];
    for (int k = begin; k < end; ++k) {
        delta[k] = 0.;
        order[k] = -1;
        clocks[k] = damage[k];
    }
    if (begin == end || patches[begin].channel < 0 || channels[patches[begin].channel].fracture_pixels || !channels[patches[begin].channel].opening.whole_plate)
        return;
    PlateFrontAccess access{begin, end, patches, channels, damage, gas, delta, order, speed, pressure, clocks};
    if (channels[patches[begin].channel].opening.stochastic_front)
        advance_stochastic_plate(access, *step);
    else
        advance_plate_front(access, *step);
}
// Every gas donor budgets ALL its outgoing fracture requests once, including
// independent legacy patches. This prevents two plates spending the same gas U.
__global__ void plate_fracture_budget_kernel(int count, DeviceRows rows, const DeviceChannel* channels,
                                             const int* offsets, const DeviceShellPatch* patches,
                                             const ShellDamageState* damage, const GasState* gas,
                                             GasModel model, const double* delta, double* scales,
                                             const double* step, double speed, const double* pressure) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    double request = 0.;
    for (int j = rows.offsets[i]; j < rows.offsets[i + 1]; ++j) {
        const auto& c = channels[rows.ids[j]];
        if (c.from != i || !c.opening.deterministic_aperture || c.fracture_pixels)
            continue;
        const int k = offsets[c.shell] + c.shell_thermal_volume;
        const double da =
            c.opening.whole_plate ? delta[k] : leading_increment(c, patches[k], damage[k], gas, *step, speed, pressure);
        request += c.opening.fracture_energy_j_per_m2 * patches[k].area_m2 *
                   shell_remaining_barrier(damage[k].thermal) * da;
    }
    const double available = fmax(0., gas[i].mass_kg * model.cv_j_per_kg_k * (gas[i].temperature_k - 1.));
    scales[i] = request > available ? available / request : 1.;
}
// Keep only an affordable PREFIX of the proposed connected crack. Scaling each
// tile independently could create a hole beyond a predecessor that never broke.
__global__ void plate_front_afford_kernel(int count, const int* offsets, const DeviceShellPatch* patches,
                                          const DeviceChannel* channels, double* delta, const int* order,
                                          const double* scales, const ShellDamageState* damage,
                                          ShellDamageState* clocks, const GasState* gas,
                                          const double* step, double speed, const double* pressure) {
    const int object = blockIdx.x * blockDim.x + threadIdx.x;
    if (object >= count)
        return;
    const int begin = offsets[object], end = offsets[object + 1];
    if (begin == end || patches[begin].channel < 0 || channels[patches[begin].channel].fracture_pixels || !channels[patches[begin].channel].opening.whole_plate)
        return;
    if (channels[patches[begin].channel].opening.stochastic_front) {
        bool affordable = true;
        for (int k = begin; k < end; ++k)
            if (delta[k] > 0. && scales[channels[patches[k].channel].from] < 1.) affordable = false;
        if (affordable) return;
        // Do not shrink random fragments or spend the same donor energy twice.
        // Defer this face's batch; accrue its original-state hazards up to due,
        // preserving the RNG event counters until fracture can actually be paid.
        for (int k = begin; k < end; ++k) { delta[k] = 0.; clocks[k] = damage[k]; }
        PlateFrontAccess a{begin, end, patches, channels, damage, gas, delta, nullptr, speed, pressure, clocks};
        for (int i = 0; i < a.size(); ++i)
            clocks[begin+i].failure_hazard = fmin(a.threshold(i), a.hazard(i) + a.event_rate(i) * *step);
        return;
    }
    int cutoff = 2 * (end - begin) + 1;
    for (int k = begin; k < end; ++k)
        if (delta[k] > 0 && scales[channels[patches[k].channel].from] < 1.)
            cutoff = min(cutoff, order[k]);
    for (int k = begin; k < end; ++k) {
        if (order[k] > cutoff)
            delta[k] = 0.;
        else if (order[k] == cutoff)
            delta[k] *= scales[channels[patches[k].channel].from];
    }
}
