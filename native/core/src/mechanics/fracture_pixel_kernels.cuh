// Independent mechanical mesh. Coarse thermal/gas nodes own all inventories;
// pixels own only irreversible opening, hazard clocks and surface adjacency.
struct PixelView {
    int count, state_offset;
    const FracturePixel* pixels;
    const FractureBinding* bindings;
    DeviceRows by_pixel, by_channel, by_thermal, by_gas;
    const DeviceChannel* channels;
    ShellDamageState* state;
    ShellDamageState* candidate;
    double* load;
    double* delta;
    int* order;
    double* rates;
};
struct PixelAccess {
    PixelView v;
    int begin, end;
    double speed;
    __device__ int size() const { return end-begin; }
    __device__ double area(int i) const { return v.pixels[begin+i].area; }
    __device__ double open(int i) const { return fmin(1.,v.state[v.state_offset+begin+i].bulk+v.delta[begin+i]); }
    __device__ double weak_fraction(int i) const { return v.pixels[begin+i].weak_fraction; }
    __device__ double load_ratio(int i) const {
        const auto& p=v.pixels[begin+i];
        const auto& law=v.channels[p.channel].opening;
        double adjacent=0.;
        if (law.stochastic_front)
            for (int n:p.neighbors) if(n>=0) adjacent=fmax(adjacent,open(n-begin));
        return v.load[begin+i]/((open(i)<p.weak_fraction?p.weak_factor:1.)*
                                neighbor_barrier(adjacent,law.neighbor_weakening));
    }
    __device__ double rate(int i) const {
        const auto& law=v.channels[v.pixels[begin+i].channel].opening;
        const double excess=fmax(0.,load_ratio(i)-1.);
        return excess>0.?speed*law.area_rate_per_s*pow(excess,law.pressure_exponent):0.;
    }
    __device__ bool touches_open(int i) const {
        for(int n:v.pixels[begin+i].neighbors) if(n>=0 && open(n-begin)>=1.) return true;
        return false;
    }
    __device__ void advance(int i,double da,int rank) {
        const int k=begin+i;
        if(v.order[k]<0)v.order[k]=rank;
        v.delta[k]=fmin(1.-v.state[v.state_offset+k].bulk,v.delta[k]+da);
    }
    __device__ double fragment(int i) const {
        const auto& law=v.channels[v.pixels[begin+i].channel].opening;
        return fmin(law.front_fragment_fraction,(open(i)<weak_fraction(i)?weak_fraction(i):1.)-open(i));
    }
    __device__ double event_rate(int i) const { return open(i)>=1.?0.:rate(i)*(1.-open(i))/fragment(i); }
    __device__ double threshold(int i) const {
        return area_event_exponential(v.pixels[begin+i].key,v.candidate[begin+i].rupture_events,0);
    }
    __device__ double hazard(int i) const { return v.candidate[begin+i].failure_hazard; }
    __device__ void add_hazard(int i,double h) { v.candidate[begin+i].failure_hazard+=h; }
    __device__ void fire(int i,int rank) {
        auto& d=v.candidate[begin+i];
        d.failure_hazard=fmax(0.,d.failure_hazard-threshold(i));
        ++d.rupture_events; advance(i,fragment(i),rank);
    }
};
__global__ void pixel_activity_kernel(PixelView v,const GasState* gas,const double* pressure,
                                      FractureLookahead lookahead,int* active) {
    const int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=v.count || v.state[v.state_offset+k].bulk>=1.)return;
    const auto& p=v.pixels[k];const auto& law=v.channels[p.channel].opening;
    if(!law.stochastic_front || !(law.area_rate_per_s>0.))return;
    double load=0.,adjacent=0.;
    for(int j=v.by_pixel.offsets[k];j<v.by_pixel.offsets[k+1];++j){
        const auto& b=v.bindings[v.by_pixel.ids[j]];const auto& c=v.channels[b.channel];
        const double dp=fmin(shell_pressure_difference(c,gas,pressure),shell_pressure_difference(c,gas,nullptr));
        load+=b.area/p.area*dp/(c.threshold*shell_remaining_barrier(v.state[b.thermal].thermal));
    }
    for(int n:p.neighbors)if(n>=0)adjacent=fmax(adjacent,v.state[v.state_offset+n].bulk);
    const double weak=v.state[v.state_offset+k].bulk<p.weak_fraction?p.weak_factor:1.;
    load/=weak*neighbor_barrier(adjacent,law.neighbor_weakening);
    if(!(load>1.))return;
    atomicOr(active,2);
    const auto& d=v.state[v.state_offset+k];
    const double fragment=fmin(law.front_fragment_fraction,
                              (d.bulk<p.weak_fraction?p.weak_fraction:1.)-d.bulk);
    const double rate=lookahead.speed*law.area_rate_per_s*pow(load-1.,law.pressure_exponent)*
                      (1.-d.bulk)/fragment;
    if(fracture_event_due(rate,d.failure_hazard,
                         area_event_exponential(p.key,d.rupture_events,0),lookahead.duration()))
        atomicOr(active,1);
}
__global__ void pixel_sample_kernel(PixelView v,const GasState* gas,const double* pressure) {
    const int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=v.count)return;
    double load=0.,thermal=0.;
    for(int j=v.by_pixel.offsets[k];j<v.by_pixel.offsets[k+1];++j) {
        const auto& b=v.bindings[v.by_pixel.ids[j]];
        const auto& c=v.channels[b.channel];
        const double fraction=b.area/v.pixels[k].area;
        const double d=v.state[b.thermal].thermal;
        double dp=shell_pressure_difference(c,gas,pressure);
        if(c.opening.stochastic_front)dp=fmin(dp,shell_pressure_difference(c,gas,nullptr));
        load+=fraction*dp/(c.threshold*shell_remaining_barrier(d));
        thermal+=fraction*d;
    }
    v.load[k]=load;
    v.state[v.state_offset+k].thermal=fmin(1.,fmax(0.,thermal));
    v.candidate[k]=v.state[v.state_offset+k];
    v.delta[k]=0.;v.order[k]=-1;
}
__global__ void pixel_propose_kernel(int count,const int* groups,PixelView v,const double* step,double speed) {
    // One surface per block; parallel clock evaluation, serial physical events.
    const int g=blockIdx.x;
    if(g>=count)return;
    PixelAccess a{v,groups[g],groups[g+1],speed};
    if(v.channels[v.pixels[a.begin].channel].opening.stochastic_front)
        advance_stochastic_plate_parallel<128>(a,*step,v.rates+a.begin);
    else if(threadIdx.x==0)advance_plate_front(a,*step);
}
__device__ double pixel_binding_work(PixelView v,const FractureBinding& b) {
    return b.area*v.delta[b.pixel]*v.channels[b.channel].opening.fracture_energy_j_per_m2*
           shell_remaining_barrier(v.state[b.thermal].thermal);
}
__global__ void pixel_budget_kernel(int count,PixelView v,const GasState* gas,GasModel model,double* scales) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;
    double work=0.;
    for(int j=v.by_gas.offsets[i];j<v.by_gas.offsets[i+1];++j)
        work+=pixel_binding_work(v,v.bindings[v.by_gas.ids[j]]);
    const double available=fmax(0.,gas[i].mass_kg*model.cv_j_per_kg_k*(gas[i].temperature_k-1.));
    scales[i]=work>available?available/work:1.;
}
__global__ void pixel_afford_kernel(int count,const int* groups,PixelView v,const double* scales,
                                     const double* step,double speed) {
    const int g=blockIdx.x*blockDim.x+threadIdx.x;if(g>=count)return;
    const int begin=groups[g],end=groups[g+1];
    bool affordable=true;
    for(int k=begin;k<end;++k)if(v.delta[k]>0.)
        for(int j=v.by_pixel.offsets[k];j<v.by_pixel.offsets[k+1];++j)
            if(scales[v.channels[v.bindings[v.by_pixel.ids[j]].channel].from]<1.)affordable=false;
    if(affordable)return;
    // Defer an unaffordable connected front; never create holes beyond unpaid
    // predecessors. Rejected proposals do not consume RNG event counters.
    for(int k=begin;k<end;++k){v.delta[k]=0.;v.candidate[k]=v.state[v.state_offset+k];}
    PixelAccess a{v,begin,end,speed};
    if(v.channels[v.pixels[begin].channel].opening.stochastic_front)
        for(int i=0;i<a.size();++i)
            v.candidate[begin+i].failure_hazard=fmin(a.threshold(i),a.hazard(i)+a.event_rate(i)* *step);
}
__global__ void pixel_accept_kernel(PixelView v) {
    const int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=v.count)return;
    auto d=v.candidate[k];
    d.bulk=d.seam=fmin(1.,d.bulk+v.delta[k]);
    v.state[v.state_offset+k]=d;
}
__global__ void pixel_channel_kernel(int count,PixelView v,GasChannelState* states,DeviceScalar time) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count || v.by_channel.offsets[i]==v.by_channel.offsets[i+1])return;
    double area=0.,work=0.,bulk=0.,thermal=0.;
    for(int j=v.by_channel.offsets[i];j<v.by_channel.offsets[i+1];++j) {
        const auto& b=v.bindings[v.by_channel.ids[j]];
        const auto& d=v.state[v.state_offset+b.pixel];
        area+=b.area*d.bulk;work+=pixel_binding_work(v,b);
        bulk=fmax(bulk,d.bulk);thermal=fmax(thermal,d.thermal);
    }
    auto& c=states[i];
    c.opening_fraction=fmin(1.,area/v.channels[i].area);
    c.effective_area_m2=area;c.fracture_work_j+=work;
    c.max_bulk_damage=bulk;c.max_thermal_damage=thermal;
    if(!c.open && area>0.){c.open=true;c.opened_s=time;}
}
__global__ void pixel_spend_kernel(int count,PixelView v,GasState* gas,GasModel model) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;
    double work=0.;
    for(int j=v.by_gas.offsets[i];j<v.by_gas.offsets[i+1];++j)
        work+=pixel_binding_work(v,v.bindings[v.by_gas.ids[j]]);
    if(work==0.)return;
    auto& g=gas[i];g.energy_j-=work;
    g.temperature_k=model.reference_temperature_k+g.energy_j/(g.mass_kg*model.cv_j_per_kg_k);
    g.pressure_pa=g.mass_kg*model.specific_r_j_per_kg_k*g.temperature_k/g.free_volume_m3;
}
__global__ void pixel_solid_kernel(int count,PixelView v,ThermalState* solid,const DeviceVolume* volumes,
                                    const Material* materials,double speed) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count || v.by_thermal.offsets[i]==v.by_thermal.offsets[i+1])return;
    double area=0.,opened=0.;
    for(int j=v.by_thermal.offsets[i];j<v.by_thermal.offsets[i+1];++j) {
        const auto& b=v.bindings[v.by_thermal.ids[j]];
        area+=b.area;opened+=b.area*v.state[v.state_offset+b.pixel].bulk;
    }
    auto& d=v.state[i];d.bulk=d.seam=opened/area;
    solid[i].damage=shell_material_damage(d,0.);
    if(solid[i].damage>=1.)solid[i].mode=CellMode::Spent;
    close_thermal_state(materials[volumes[i].object],volumes[i],solid[i],speed);
}
