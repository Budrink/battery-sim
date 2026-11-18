#include "battery_native/gas/transport/statistical_map_bank.hpp"
#include <algorithm>
#include <stdexcept>
#include <utility>

namespace battery::gas_sampling {
void validate_map_bank(const kawasaki::Network& n,const MapBank& bank) {
    if(bank.partitions<1 || bank.slots<1 || bank.offsets.size()!=std::size_t(bank.partitions*bank.slots+1) ||
       bank.offsets.front()!=0 || bank.offsets.back()!=int(bank.edges.size()))
        throw std::invalid_argument("Invalid statistical map bank layout");
    std::vector<int> seen(n.edges.size());
    for(std::size_t m=0;m+1<bank.offsets.size();++m) {
        if(bank.offsets[m]>bank.offsets[m+1])throw std::invalid_argument("Unordered map offsets");
        std::vector<bool> occupied(n.initial.size());
        for(int j=bank.offsets[m];j<bank.offsets[m+1];++j) {
            const int e=bank.edges[j];
            if(e<0 || e>=int(n.edges.size()))throw std::invalid_argument("Invalid statistical map edge");
            const auto& link=n.edges[e];
            if(occupied[link.a] || occupied[link.b])throw std::invalid_argument("Overlapping statistical pairs");
            occupied[link.a]=occupied[link.b]=true;++seen[e];
        }
    }
    for(int count:seen)if(count!=bank.partitions)
        throw std::invalid_argument("Biased statistical map bank incidence");
}
MapBank build_map_bank(const kawasaki::Network& n,int partitions,std::uint64_t seed) {
    if(partitions<1 || partitions>128)throw std::invalid_argument("Map partitions must be 1..128");
    if(n.initial.empty() || n.edges.empty())return {};
    for(const auto& e:n.edges)
        if(e.a<0 || e.b<0 || e.a==e.b || e.a>=int(n.initial.size()) || e.b>=int(n.initial.size()))
            throw std::invalid_argument("Invalid map topology");
    std::vector<std::vector<std::vector<int>>> banks;
    int slots=0;
    for(int b=0;b<partitions;++b) {
        const auto key=map_hash(seed^std::uint64_t(b));
        const auto shift=map_bounded(key,unsigned(n.initial.size()));
        std::vector<std::pair<std::uint64_t,int>> priority;
        for(int e=0;e<int(n.edges.size());++e) {
            // Shift the traversal origin and randomize priorities, not physical
            // endpoints. Irregular/cylindrical meshes are NOT periodic grids:
            // translating finished pairs would invent links through walls.
            auto a=(unsigned(n.edges[e].a)+shift)%n.initial.size();
            auto c=(unsigned(n.edges[e].b)+shift)%n.initial.size();
            if(a>c)std::swap(a,c);
            priority.push_back({map_hash(key^map_hash(a)^map_hash(c+0x100000001ULL)^map_hash(e)),e});
        }
        std::sort(priority.begin(),priority.end());
        std::vector<std::vector<int>> colors;
        std::vector<std::vector<bool>> occupied;
        for(const auto& item:priority) {
            const int e=item.second;const auto& link=n.edges[e];
            int color=0;
            while(color<int(colors.size()) && (occupied[color][link.a] || occupied[color][link.b]))++color;
            if(color==int(colors.size())){colors.emplace_back();occupied.emplace_back(n.initial.size(),false);}
            occupied[color][link.a]=occupied[color][link.b]=true;
            colors[color].push_back(e);
        }
        slots=std::max(slots,int(colors.size()));banks.push_back(std::move(colors));
    }
    // Keep empty padding maps: dropping them biases edges in shorter colorings.
    std::vector<std::pair<std::uint64_t,int>> permutation;
    for(int m=0;m<partitions*slots;++m)permutation.push_back({map_hash(seed^map_hash(m)^0x62616e6bULL),m});
    std::sort(permutation.begin(),permutation.end());
    MapBank result;result.partitions=partitions;result.slots=slots;result.offsets={0};
    for(const auto& p:permutation) {
        const auto& bank=banks[p.second/slots];const int color=p.second%slots;
        if(color<int(bank.size()))result.edges.insert(result.edges.end(),bank[color].begin(),bank[color].end());
        result.offsets.push_back(int(result.edges.size()));
    }
    // Fingerprint the actual layout, not the seed: for a one-edge topology
    // every seeded bank is identical (useful for independent MC replicas).
    auto hash=map_hash(0x6d617062616e6b01ULL);
    for(const auto& e:n.edges){hash=map_hash(hash^unsigned(e.a));hash=map_hash(hash^unsigned(e.b));}
    for(int x:result.offsets)hash=map_hash(hash^unsigned(x));
    for(int x:result.edges)hash=map_hash(hash^unsigned(x));
    result.fingerprint=hash;
    validate_map_bank(n,result);return result;
}
}
