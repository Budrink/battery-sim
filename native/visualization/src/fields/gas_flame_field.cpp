#include "battery_native/fields/gas_display.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>

namespace battery {
void GasDisplayModel::build_flame_support() {
    // Shared vertices reconstruct ONE continuous optical field. Join only
    // geometrically touching regions connected by an actual gas channel.
    std::map<std::array<long long, 3>, int> vertices;
    std::vector<std::array<int, 8>> ids(geometry_.gas.size());
    for (std::size_t i = 0; i < geometry_.gas.size(); ++i) {
        const auto& g = geometry_.gas[i];
        for (int c = 0; c < 8; ++c) {
            const std::array<long long, 3> key{
                std::llround((g.center.x + ((c & 1) ? .5 : -.5) * g.size.x) * 1e8),
                std::llround((g.center.y + ((c & 2) ? .5 : -.5) * g.size.y) * 1e8),
                std::llround((g.center.z + ((c & 4) ? .5 : -.5) * g.size.z) * 1e8)};
            const auto [it, inserted] = vertices.try_emplace(key, int(flame_corners_.size()));
            if (inserted)
                flame_corners_.emplace_back();
            ids[i][c] = it->second;
            flame_corners_[it->second].samples.emplace_back(int(i), c);
        }
    }
    for (const auto& link : links_) {
        if (link.from < 0)
            continue;
        for (int a : ids[link.from])
            for (int b : ids[link.to])
                if (a == b) {
                    auto& corner = flame_corners_[a];
                    int ia = -1, ib = -1;
                    for (std::size_t k = 0; k < corner.samples.size(); ++k) {
                        if (corner.samples[k].first == link.from)
                            ia = int(k);
                        if (corner.samples[k].first == link.to)
                            ib = int(k);
                    }
                    if (ia >= 0 && ib >= 0)
                        corner.joins.push_back({link.channel, ia, ib});
                }
        const auto& a = geometry_.gas[link.from];
        const auto& b = geometry_.gas[link.to];
        const double ca[]{a.center.x, a.center.y, a.center.z}, cb[]{b.center.x, b.center.y, b.center.z};
        const double sa[]{a.size.x, a.size.y, a.size.z}, sb[]{b.size.x, b.size.y, b.size.z};
        for (int axis = 0; axis < 3; ++axis) {
            const double distance = cb[axis] - ca[axis];
            if (std::abs(std::abs(distance) - .5 * (sa[axis] + sb[axis])) > 1e-8)
                continue;
            bool overlaps = true;
            for (int k = 0; k < 3; ++k)
                if (k != axis)
                    overlaps &= std::abs(cb[k] - ca[k]) < .5 * (sa[k] + sb[k]) - 1e-9;
            if (!overlaps)
                continue;
            const int face = 2 * axis + (distance > 0);
            flame_faces_.push_back({link.channel, link.from, face});
            flame_faces_.push_back({link.channel, link.to, face ^ 1});
        }
    }
}
void GasDisplayModel::reconstruct_flame(const VisualFrame& frame, GasDisplayState& out) const {
    const auto open = [&](int channel) { return frame.process.channels[channel].effective_area_m2 > 0.; };
    std::vector<int> parent, count;
    std::vector<double> sum;
    for (const auto& vertex : flame_corners_) {
        parent.resize(vertex.samples.size());
        std::iota(parent.begin(), parent.end(), 0);
        count.assign(parent.size(), 0);
        sum.assign(parent.size(), 0.);
        const auto root = [&](int i) {
            while (parent[i] != i)
                i = parent[i];
            return i;
        };
        for (const auto& join : vertex.joins)
            if (open(join[0]))
                parent[root(join[1])] = root(join[2]);
        for (std::size_t i = 0; i < parent.size(); ++i) {
            const double p = out.regions[vertex.samples[i].first].combustion_power_density_w_m3;
            const int r = root(int(i));
            sum[r] += p / (p + 1e6);
            ++count[r];
        }
        for (std::size_t i = 0; i < parent.size(); ++i) {
            const auto [region, corner] = vertex.samples[i];
            const int r = root(int(i));
            out.regions[region].flame_corners[corner] = float(sum[r] / count[r]);
        }
    }
    for (const auto& face : flame_faces_)
        if (open(face[0]))
            out.regions[face[1]].flame_open_faces |= 1u << face[2];
}
} // namespace battery
