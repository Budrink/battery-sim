#pragma once

namespace battery {
// Exact same event order as advance_stochastic_plate, but pixels of one
// surface evaluate their clocks in parallel. Rates stay frozen until EVERY
// clock has advanced; only then does thread 0 fire the winning event.
template<int Threads, class Access>
__device__ void advance_stochastic_plate_parallel(Access& a,double dt,double* rates) {
    __shared__ double waits[Threads];
    __shared__ int indices[Threads];
    const int lane=threadIdx.x;
    int rank=0;
    while(dt>0.) {
        double wait=dt;int selected=-1;
        for(int i=lane;i<a.size();i+=Threads) {
            const double rate=a.event_rate(i);rates[i]=rate;
            if(!(rate>0.) || a.open(i)>=1.)continue;
            const double at=fmax(0.,a.threshold(i)-a.hazard(i))/rate;
            if(at<=wait){wait=at;selected=i;}
        }
        waits[lane]=wait;indices[lane]=selected;
        __syncthreads();
        for(int width=Threads/2;width; width/=2) {
            if(lane<width) {
                // Serial code uses <=, hence the LAST pixel wins exact ties.
                const double other=waits[lane+width];const int index=indices[lane+width];
                if(other<waits[lane] || (other==waits[lane] && index>indices[lane])) {
                    waits[lane]=other;indices[lane]=index;
                }
            }
            __syncthreads();
        }
        wait=waits[0];selected=indices[0];
        for(int i=lane;i<a.size();i+=Threads)a.add_hazard(i,rates[i]*wait);
        __syncthreads();
        dt=fmax(0.,dt-wait);
        if(selected<0)break;
        if(lane==0)a.fire(selected,rank);
        ++rank;
        __syncthreads();
    }
}
} // namespace battery
