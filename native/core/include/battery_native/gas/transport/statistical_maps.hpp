#pragma once
#include <cstdint>
#include <vector>

#ifdef __CUDACC__
#define GSM_HD __host__ __device__
#else
#define GSM_HD
#endif
namespace battery::gas_sampling {
// A bank contains B independent complete colorings, padded to the SAME K
// slots. Each physical edge occurs B times among B*K maps: P(edge)=1/K.
// Draw M maps, not a complete coloring. Expected visits=M/K; a selected pair
// represents dt*K/M. Bank size changes diversity, never the physical clock.
struct MapBank {
    int partitions=0, slots=0;
    std::vector<int> offsets, edges;
    std::uint64_t fingerprint=0;
};
struct StatisticalMaps {
    int count=0, slots=0, draws=0;
    const int* offsets=nullptr;
    const int* edges=nullptr;
    std::uint64_t* epoch=nullptr;
    GSM_HD bool enabled() const { return count>0 && draws>0 && epoch; }
    GSM_HD double exposure(double dt) const { return dt*slots/draws; }
};
GSM_HD inline std::uint64_t map_hash(std::uint64_t x) {
    x+=0x9e3779b97f4a7c15ULL;
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x=(x^(x>>27))*0x94d049bb133111ebULL;
    return x^(x>>31);
}
GSM_HD inline unsigned map_bounded(std::uint64_t key,unsigned count) {
    const auto threshold=(std::uint64_t(0)-count)%count;
    for(std::uint64_t attempt=0;;++attempt) {
        const auto value=map_hash(key+attempt*0x9e3779b97f4a7c15ULL);
        if(value>=threshold)return unsigned(value%count);
    }
}
GSM_HD inline unsigned map_gcd(unsigned a,unsigned b) {
    while(b){const unsigned t=a%b;a=b;b=t;}return a;
}
GSM_HD inline void draw_maps(int* order,int draws,int count,std::uint64_t seed,std::uint64_t epoch) {
    const auto key=map_hash(seed^0x73686966746d6170ULL)^map_hash(epoch);
    const unsigned shift=map_bounded(key,unsigned(count));
    unsigned stride=1+map_bounded(key^0x7065726d757465ULL,unsigned(count));
    while(map_gcd(stride,unsigned(count))!=1)stride=stride%unsigned(count)+1;
    for(int k=0;k<draws;++k)
        order[k]=int((shift+std::uint64_t(k)*stride)%unsigned(count));
}
} // namespace battery::gas_sampling
#undef GSM_HD
