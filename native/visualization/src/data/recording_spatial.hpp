#pragma once
#include "battery_native/data/visual_frame.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace battery {
// Presentation-only octants. Each shell face is already a separate object;
// neither its temperature nor the exact object/charge/balance diagnostics mix
// with the battery contents. Reconstructed colours are explicitly approximate.
struct RecordingSpatial {
    std::vector<std::size_t> groups;
    std::vector<double> weights, totals;
    explicit RecordingSpatial(const ThermalMesh& mesh) {
        const auto count = mesh.object_offsets.empty() ? 0 : mesh.object_offsets.size()-1;
        std::vector<std::array<double,3>> low(count, {INFINITY,INFINITY,INFINITY});
        auto high=low;
        for(auto& x:high) x={-INFINITY,-INFINITY,-INFINITY};
        for(const auto& v:mesh.volumes) {
            const std::array<double,3> c{v.local_center_m.x,v.local_center_m.y,v.local_center_m.z};
            for(int k=0;k<3;++k) {low.at(v.object)[k]=std::min(low[v.object][k],c[k]);high[v.object][k]=std::max(high[v.object][k],c[k]);}
        }
        totals.assign(count*8,0.);
        for(const auto& v:mesh.volumes) {
            const std::array<double,3> c{v.local_center_m.x,v.local_center_m.y,v.local_center_m.z};
            unsigned octant=0;
            for(int k=0;k<3;++k) if(c[k]>(low[v.object][k]+high[v.object][k])*.5)octant|=1u<<k;
            const auto group=std::size_t(v.object)*8+octant;
            const double w=v.physical_volume_m3>0?v.physical_volume_m3:std::max(1e-30,v.size_m.x*v.size_m.y*v.size_m.z);
            groups.push_back(group);weights.push_back(w);totals[group]+=w;
        }
    }
    std::vector<std::array<float,4>> reduce(const std::vector<std::array<float,4>>& source) const {
        if(source.size()!=groups.size())throw std::runtime_error("Recording field does not match mesh");
        std::vector<std::array<double,4>> sum(totals.size());
        for(std::size_t i=0;i<source.size();++i)for(int k=0;k<4;++k)sum[groups[i]][k]+=weights[i]*source[i][k];
        std::vector<std::array<float,4>> out(totals.size());
        for(std::size_t i=0;i<out.size();++i)if(totals[i]>0)for(int k=0;k<4;++k) {
            const double scale=k==0?4.:255.;
            out[i][k]=float(std::round(sum[i][k]/totals[i]*scale)/scale);
        }
        return out;
    }
    void expand(VisualFrame& f) const {
        if(f.samples.size()!=totals.size())throw std::runtime_error("Invalid recording keypoint count");
        auto points=std::move(f.samples);f.samples.resize(groups.size());
        for(std::size_t i=0;i<groups.size();++i)f.samples[i]=points[groups[i]];
    }
};
} // namespace battery
