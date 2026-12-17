// A reduced common-voltage electrical network, independent of the thermal mesh.
// Parallel shunt conductances are weighted by original physical volume f_i.
// E'=-E sum(f_i*g_i)/tau; local heat follows f_i*g_i, NOT local remaining E_i.
// Per-volume reserves are bookkeeping shares of one connected reservoir.
// Fixed 128-thread blocks, GPU reductions only, no host readbacks/atomics.
__global__ void shared_short_reserve_kernel(const int* ids, const int* offsets,
                                           const ThermalState* state, double* reserve,
                                           const Material* materials, double horizon, RuntimeParameters runtime,
                                           DeviceScalar time_input) {
    const int object=ids[blockIdx.x], lane=threadIdx.x;
    if (!runtime.modules.internal_short) {
        if (lane == 0) reserve[object] = 0.;
        return;
    }
    const double speed = runtime.modules.solid_runaway ? runtime.runaway_power_scale : 0.;
    double q=0.;
    const auto& m=materials[object];
    const auto& c=m.conversion;
    const double charge_aging=charge_degradation_rate(c,m.electrical,
        maximum_charging_current(m.electrical,m.current,time_input,double(time_input)+horizon),
        runtime.modules);
    for(int i=offsets[object]+lane;i<offsets[object+1];i+=128)
        q+=(c.internal_short_degradation_limited && !internal_short_pre_latched(c))
            ?internal_short_accessible_bound(c,state[i],horizon,speed,charge_aging)
            :state[i].precursor_charge_energy_j;
    __shared__ double sums[128];sums[lane]=q;__syncthreads();
    for(int stride=64;stride;stride/=2) {
        if(lane<stride)sums[lane]+=sums[lane+stride];
        __syncthreads();
    }
    if(lane==0)reserve[object]=sums[0];
}
template<bool Leading>
__device__ void degradation_short_stage(int object, int lane, const int* offsets,
    const DeviceVolume* volumes, const Material& m, const ThermalState* old,
    ThermalState* local, double* heat, double dt, double speed) {
    const auto& c=m.conversion;
    if (internal_short_pre_latched(c)) {
        double reserve=0.;
        for(int i=offsets[object]+lane;i<offsets[object+1];i+=128)
            reserve+=(Leading?old[i]:local[i]).precursor_charge_energy_j;
        __shared__ double qs[128];
        qs[lane]=reserve;__syncthreads();
        for(int stride=64;stride;stride/=2) {
            if(lane<stride) qs[lane]+=qs[lane+stride];
            __syncthreads();
        }
        const double exposure=speed*(.5*dt)/c.internal_short_time_s;
        const double released=qs[0]*(-expm1(-exposure));
        for(int i=offsets[object]+lane;i<offsets[object+1];i+=128) {
            auto s=Leading?old[i]:local[i];
            const double f=volumes[i].capacity_j_per_k/m.capacity;
            discharge_internal_short(s,exposure);
            const double q=released*f;
            s.released_energy_j+=q;
            if (s.internal_short_threshold > 0.)
                s.internal_short_hazard=s.internal_short_threshold;
            local[i]=s;
            heat[i]=q+(Leading?0.:heat[i]);
        }
        return;
    }
    double reserve=0.,conductance=0.,rate=0.;
    for(int i=offsets[object]+lane;i<offsets[object+1];i+=128) {
        const auto& s=Leading?old[i]:local[i];
        const double f=volumes[i].capacity_j_per_k/m.capacity;
        reserve+=internal_short_accessible_energy(c,s);
        conductance+=f*internal_short_gate(c,s.degraded_mass_kg/(c.mass_kg*f));
        rate+=internal_short_hazard_rate(c,s,f,speed);
    }
    __shared__ double qs[128],gs[128],rs[128],next_hazard,active_time;
    qs[lane]=reserve;gs[lane]=conductance;rs[lane]=rate;__syncthreads();
    for(int stride=64;stride;stride/=2) {
        if(lane<stride){qs[lane]+=qs[lane+stride];gs[lane]+=gs[lane+stride];rs[lane]+=rs[lane+stride];}
        __syncthreads();
    }
    if(lane==0) {
        const auto& first=Leading?old[offsets[object]]:local[offsets[object]];
        next_hazard=first.internal_short_hazard;
        active_time=advance_short_hazard(next_hazard,first.internal_short_threshold,rs[0],.5*dt);
    }
    __syncthreads();
    const double exposure=gs[0]*speed*active_time/c.internal_short_time_s;
    const double released=qs[0]*(-expm1(-exposure));
    for(int i=offsets[object]+lane;i<offsets[object+1];i+=128) {
        auto s=Leading?old[i]:local[i];
        const double f=volumes[i].capacity_j_per_k/m.capacity;
        const double weight=f*internal_short_gate(c,s.degraded_mass_kg/(c.mass_kg*f));
        discharge_accessible_short(c,s,exposure);
        const double q=gs[0]>0.?released*weight/gs[0]:0.;
        s.released_energy_j+=q;s.internal_short_hazard=next_hazard;
        local[i]=s;heat[i]=q+(Leading?0.:heat[i]);
    }
}
template<bool Leading>
__global__ void shared_short_kernel(const int* ids, const int* offsets,
                                    const DeviceVolume* volumes, const Material* materials,
                                    const ThermalState* old, ThermalState* local,
                                    double* heat, const double* step, RuntimeParameters runtime,
                                    DeviceScalar time_input, const ElectricalState* electrical) {
    const int object=ids[blockIdx.x],lane=threadIdx.x;
    if (!runtime.modules.internal_short) {
        if constexpr (Leading) {
            for(int i=offsets[object]+lane;i<offsets[object+1];i+=128) {
                local[i]=old[i];
                heat[i]=0.;
            }
        }
        return;
    }
    const double speed = runtime.runaway_power_scale;
    const double solid_speed = runtime.modules.solid_runaway ? runtime.runaway_power_scale : 0.;
    const auto& m=materials[object];const auto& c=m.conversion;
    const double dt=*step;
    if(c.internal_short_degradation_limited) {
        degradation_short_stage<Leading>(object,lane,offsets,volumes,m,old,local,heat,dt,speed);
        return;
    }
    const double charging=m.electrical.enabled
        ? (m.electrical.voltage_limited_current ? electrical[object].step_charge_c
           : positive_current_integral(m.electrical,m.current,time_input,dt))/dt : 0.;
    const double charge_aging=charge_degradation_rate(c,m.electrical,charging,runtime.modules);
    double reserve=0.,exposure=0.;
    for(int i=offsets[object]+lane;i<offsets[object+1];i+=128) {
        const auto& s=old[i];const double f=volumes[i].capacity_j_per_k/m.capacity;
        const double d=s.degraded_mass_kg/(c.mass_kg*f),h=healthy_mass(s)/(c.mass_kg*f);
        const double r=degradation_rate(c,s.temperature_k)*solid_speed+charge_aging;
        const double first=internal_short_exposure(c,d,h,r,.5*dt)*speed;
        const double x=Leading?first:fmax(0.,internal_short_exposure(c,d,h,r,dt)*speed-first);
        reserve+=(Leading?s:local[i]).precursor_charge_energy_j;
        exposure+=f*x;
    }
    __shared__ double qs[128],xs[128];qs[lane]=reserve;xs[lane]=exposure;__syncthreads();
    for(int stride=64;stride;stride/=2) {
        if(lane<stride){qs[lane]+=qs[lane+stride];xs[lane]+=xs[lane+stride];}
        __syncthreads();
    }
    const double released=qs[0]*(-expm1(-xs[0]));
    for(int i=offsets[object]+lane;i<offsets[object+1];i+=128) {
        const auto& previous=old[i];auto s=Leading?previous:local[i];
        const double f=volumes[i].capacity_j_per_k/m.capacity;
        const double d=previous.degraded_mass_kg/(c.mass_kg*f),h=healthy_mass(previous)/(c.mass_kg*f);
        const double r=degradation_rate(c,previous.temperature_k)*solid_speed+charge_aging;
        const double first=internal_short_exposure(c,d,h,r,.5*dt)*speed;
        const double x=Leading?first:fmax(0.,internal_short_exposure(c,d,h,r,dt)*speed-first);
        // Debit every inventory by the same fraction; credit heat to open paths.
        discharge_internal_short(s,xs[0]);
        const double q=xs[0]>0.?released*(f*x/xs[0]):0.;
        s.released_energy_j+=q;
        local[i]=s;
        heat[i]=q+(Leading?0.:heat[i]);
    }
}
