// GPU controller. These kernels select and validate work; they do not change
// constitutive laws or waive the reference solver's acceptance criteria.
__global__ void batch_start(DeviceBatchState* s, double time, double end, double max_dt,
                             unsigned capacity, std::uint64_t sequence) {
    *s = {};
    s->time = time; s->end = end; s->max_dt = max_dt;
    s->capacity = capacity; s->heat_sequence = sequence;
}
__global__ void batch_begin_step(DeviceBatchState* s, cudaGraphConditionalHandle retry) {
    s->cap = fmin(s->max_dt, s->end-s->time);
    s->evaluation_time = s->time;
    s->retries = 0;
    cudaGraphSetConditional(retry, !s->error);
}
__global__ void batch_heaters(int count, const HeatingControlLaw* laws,
                              const HeatingProtocolState* old, HeatingProtocolState* proposed,
                              const CellState* cells, Material* materials, CurrentPoint* points,
                              DeviceBatchState* s) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= count) return;
    const auto& law = laws[i];
    const double t = cells[law.sensor_object].temperature_k;
    if (!isfinite(t) || t <= 0. || s->time < old[i].previous_time_s) {
        atomicExch(&s->error, 5); return;
    }
    const auto state = heating_control(law, old[i], s->time, t);
    proposed[i] = state;
    auto& m = materials[law.heater_object];
    const double current = sqrt(state.commanded_power_w/m.electrical.resistance_ohm);
    points[law.heater_object] = {0., current*m.electrical.resistance_ohm};
    m.electrical.current_a = current;
    m.current = {nullptr, 0};
    m.voltage = {points+law.heater_object, 1};
}
__device__ double batch_select_step(DeviceBatchState* s, double* dt, const double* hard, double floor) {
    const double requested = *dt;
    const double selected = floor > 0. ? bounded_time_step(requested, *hard, s->cap, floor) : requested;
    if (!isfinite(requested) || requested <= 0. || !isfinite(selected) || selected <= 0.) {
        s->error = 1; return 0.;
    }
    s->floor_activations += selected > requested;
    return selected;
}
__global__ void batch_select_before(DeviceBatchState* s, double* dt, const double* hard,
                                     double floor, const int* active, bool leading,
                                     double heat_limit,
                                     cudaGraphConditionalHandle valid, cudaGraphConditionalHandle retry) {
    s->before = batch_select_step(s, dt, hard, floor);
    const int flags = active ? *active : 3;
    const bool fracture_due = leading && (flags & 1);
    const bool leading_needed = leading && (flags != 0);
    s->fracture_steps = fracture_due ? max(1, int(ceil(s->before/.005))) : 1;
    s->interval = s->before/s->fracture_steps;
    *dt = leading_needed ? s->interval : s->before;
    // The second limit proposal has the accepted first cap, as in the host path.
    s->cap = s->before;
    if (!s->error && !leading_needed) {
        s->duration = s->before;
        if (s->before > heat_limit*(1.+1e-12)) s->error = 7;
        cudaGraphSetConditional(valid, 0);
        cudaGraphSetConditional(retry, 0);
        return;
    }
    cudaGraphSetConditional(valid, !s->error);
    if (s->error) cudaGraphSetConditional(retry, 0);
}
__global__ void batch_select_after(DeviceBatchState* s, double* dt, const double* hard,
                                    double floor, double heat_limit, cudaGraphConditionalHandle retry) {
    const double after = batch_select_step(s, dt, hard, floor);
    if (!s->error && after < s->before*(1.-1e-12)) {
        ++s->total_retries;
        if (.95*after < fmin(s->before, floor)) ++s->floor_bounded_retries;
        if (++s->retries >= 32) s->error = 2;
        s->cap = retry_time_cap(s->before, after, fmin(s->before, floor));
        cudaGraphSetConditional(retry, !s->error);
        return;
    }
    s->duration = after;
    s->interval = after/s->fracture_steps;
    *dt = after;
    // This graph uses one solid sweep; coupled MC retains its original CFL.
    if (!s->error && after > heat_limit*(1.+1e-12)) s->error = 7;
    cudaGraphSetConditional(retry, 0);
}
__global__ void batch_proposal_ready(DeviceBatchState* s, cudaGraphConditionalHandle valid) {
    cudaGraphSetConditional(valid, !s->error);
}
__global__ void batch_mass_next(DeviceBatchState* s, double* dt, cudaGraphConditionalHandle more) {
    ++s->gas_passes;
    ++s->stage;
    const bool active = s->stage < s->fracture_steps;
    s->evaluation_time = active ? s->time+s->stage*s->interval : s->time;
    *dt = active ? s->interval : s->duration;
    cudaGraphSetConditional(more, active);
}
__global__ void batch_mass_begin(DeviceBatchState* s) { s->stage = 0; }
__global__ void batch_check(DeviceBatchState* s, const StepResult* result, double floor,
                             cudaGraphConditionalHandle commit) {
    const auto r = *result;
    if (r.gas_error) { s->error = 4; s->failed = r; }
    else if (r.invalid || !isfinite(r.dt) || r.dt <= 0. || s->time+r.dt == s->time) {
        s->error = 3; s->failed = r;
    } else if (floor > 0. && s->cap >= floor*(1.-1e-12) && r.dt < floor*(1.-1e-12)) s->error = 1;
    cudaGraphSetConditional(commit, !s->error);
}
__global__ void batch_commit_clock(DeviceBatchState* s, double floor, bool stochastic) {
    s->last_dt = s->duration;
    s->time += s->duration;
    ++s->steps;
    if (stochastic) ++s->heat_sequence;
    if (floor > 0.) {
        if (s->duration < floor*(1.-1e-12)) ++s->aligned_short_steps;
        else if (s->minimum_regular_step == 0. || s->duration < s->minimum_regular_step)
            s->minimum_regular_step = s->duration;
    }
}
__global__ void batch_continue(DeviceBatchState* s, cudaGraphConditionalHandle run) {
    cudaGraphSetConditional(run, !s->error && s->steps < s->capacity && s->time < s->end-1e-12);
}
__global__ void batch_pack_sample(const DeviceBatchState* s, unsigned char* output,
                                   std::size_t header_bytes, std::size_t sample_bytes,
                                   int nc, const CellState* cells, int ne, const InterfaceState* edges,
                                   int ng, const GasState* gas, int nch, const GasChannelState* channels,
                                   int nh, const HeatingProtocolState* heaters) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    auto* record = output+header_bytes+s->steps*sample_bytes;
    if (!i) *reinterpret_cast<BatchSampleHeader*>(record) = {s->time+s->duration, s->duration};
    auto* c = reinterpret_cast<CellState*>(record+sizeof(BatchSampleHeader));
    auto* e = reinterpret_cast<InterfaceState*>(c+nc);
    auto* g = reinterpret_cast<double*>(e+ne);
    auto* ch = reinterpret_cast<ChannelObservation*>(g+ng);
    auto* h = reinterpret_cast<HeatingProtocolState*>(ch+nch);
    if (i < nc) c[i] = cells[i];
    if (i < ne) e[i] = edges[i];
    if (i < ng) g[i] = gas[i].temperature_k;
    if (i < nch) ch[i] = {channels[i].opened_s, channels[i].open};
    if (i < nh) h[i] = heaters[i];
}
