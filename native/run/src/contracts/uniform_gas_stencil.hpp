// Included in the enclosure compiler's anonymous namespace, after cut-cell
// merging. Diagonals are numerical quadrature links, NOT extra physical faces.
// Thermal solid contacts and their areas are never scaled here.
void connect_uniform_26(J& out, const UniformGasGrid& grid, const std::string& id, double cd) {
    auto& channels = out["gas_network"]["channels"];
    const auto& geometry = out["metadata"]["gas_volume_geometry"];
    struct Node {
        std::string id;
        int slot;
        V center;
        std::vector<Box> fluid;
    };
    std::vector<Node> nodes;
    std::map<std::string, int> ids;
    std::map<int, std::vector<int>> slots;
    for (const auto& [name, g] : geometry.items())
        if (name.starts_with(id + "-air-")) {
            Node n{name, g.at("lattice_index"), g.at("fluid_centroid_m").get<V>(), {}};
            for (const auto& f : g.at("fluid_fragments"))
                n.fluid.push_back({f.at("low_m").get<V>(), f.at("high_m").get<V>()});
            ids[name] = nodes.size();
            slots[n.slot].push_back(nodes.size());
            nodes.push_back(n);
        }
    if (nodes.empty())
        return;
    const auto metric = [&](int a, int b) {
        V h{};
        const auto& sa = grid.supports[nodes[a].slot];
        const auto& sb = grid.supports[nodes[b].slot];
        for (int d = 0; d < 3; ++d)
            h[d] = .5 * (sa.hi[d] - sa.lo[d] + sb.hi[d] - sb.lo[d]);
        return h;
    };
    const auto xyz = [&](int slot) {
        return std::array<int, 3>{slot % grid.divisions[0], slot / grid.divisions[0] % grid.divisions[1],
                                  slot / (grid.divisions[0] * grid.divisions[1])};
    };
    const auto slotof = [&](const std::array<int, 3>& p) {
        return p[0] + grid.divisions[0] * (p[1] + grid.divisions[1] * p[2]);
    };
    std::map<std::pair<int, int>, double> open_faces;
    for (auto& ch : channels) {
        const auto a = ids.find(ch.at("from")), b = ids.find(ch.at("to"));
        if (a == ids.end() || b == ids.end())
            continue;
        const int axis = ch.at("mixing_axis");
        const double area = ch.at("area_m2");
        const auto h = metric(a->second, b->second);
        const double vmax = std::max({h[0] * h[0], h[1] * h[1], h[2] * h[2]});
        const auto& support = grid.supports[nodes[a->second].slot];
        const double full = volume(support) / (support.hi[axis] - support.lo[axis]);
        const double aperture = std::clamp(area / full, 0., 1.);
        open_faces[{a->second, b->second}] = aperture;
        open_faces[{b->second, a->second}] = aperture;
        // Positive 27-point stencil: off-axis Lebedev weights take 5/7 of
        // each cubic second moment; retain the remainder on physical faces.
        // Rectangular grids use h_max for diagonals and an axial correction.
        const double factor = 1. - (5. / 7.) * h[axis] * h[axis] / vmax;
        ch["stencil_weight"] = factor;
        out["metadata"]["gas_stencil_links"][ch.at("id").get<std::string>()] = {
            {"physical_face_area_m2", area}, {"quadrature_factor", factor}, {"kind", "face"}};
    }
    const auto visible = [&](const Node& a, const Node& b, const std::array<int, 3>& pa,
                             const std::array<int, 3>& pb) {
        // Cover the complete straight segment with exact CSG fluid boxes.
        // Bounding boxes alone would tunnel through sub-grid insulation.
        std::vector<std::pair<double, double>> intervals;
        for (int z = std::min(pa[2], pb[2]); z <= std::max(pa[2], pb[2]); ++z)
            for (int y = std::min(pa[1], pb[1]); y <= std::max(pa[1], pb[1]); ++y)
                for (int x = std::min(pa[0], pb[0]); x <= std::max(pa[0], pb[0]); ++x) {
                    const auto found = slots.find(slotof({x, y, z}));
                    if (found == slots.end())
                        continue;
                    for (int n : found->second)
                        for (const auto& box : nodes[n].fluid) {
                            double lo = 0., hi = 1.;
                            for (int d = 0; d < 3; ++d) {
                                const double delta = b.center[d] - a.center[d];
                                if (std::abs(delta) < 1e-15) {
                                    if (a.center[d] < box.lo[d] - eps || a.center[d] > box.hi[d] + eps)
                                        hi = -1.;
                                } else {
                                    const double t0 = (box.lo[d] - a.center[d]) / delta,
                                                 t1 = (box.hi[d] - a.center[d]) / delta;
                                    lo = std::max(lo, std::min(t0, t1));
                                    hi = std::min(hi, std::max(t0, t1));
                                }
                            }
                            if (hi >= lo)
                                intervals.push_back({lo, hi});
                        }
                }
        std::sort(intervals.begin(), intervals.end());
        double end = 0.;
        for (const auto& [lo, hi] : intervals) {
            if (lo > end + 1e-12)
                return false;
            end = std::max(end, hi);
        }
        return end >= 1. - 1e-12;
    };
    int added = 0;
    for (int a = 0; a < int(nodes.size()); ++a) {
        const auto pa = xyz(nodes[a].slot);
        for (int dz = -1; dz <= 1; ++dz)
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    const std::array<int, 3> delta{dx, dy, dz}, pb{pa[0] + dx, pa[1] + dy, pa[2] + dz};
                    const int k = dx * dx + dy * dy + dz * dz;
                    if (k < 2)
                        continue;
                    bool inside = true;
                    for (int d = 0; d < 3; ++d)
                        inside &= pb[d] >= 0 && pb[d] < grid.divisions[d];
                    if (!inside || !slots.contains(slotof(pb)))
                        continue;
                    for (int b : slots.at(slotof(pb))) {
                        if (b <= a || !visible(nodes[a], nodes[b], pa, pb))
                            continue;
                        // Every shortest Cartesian route must exist. This conservative
                        // supercover rule prevents corner-cutting past a sealed wall.
                        std::vector<int> axes;
                        for (int d = 0; d < 3; ++d)
                            if (delta[d])
                                axes.push_back(d);
                        double route_aperture = 1.;
                        do {
                            std::map<int, double> reachable{{a, 1.}};
                            auto location = pa;
                            for (int d : axes) {
                                location[d] += delta[d];
                                std::map<int, double> next;
                                if (slots.contains(slotof(location)))
                                    for (int n : slots.at(slotof(location)))
                                        for (const auto& [previous, fraction] : reachable)
                                            if (open_faces.contains({previous, n})) {
                                                const double open = std::min(fraction, open_faces.at({previous, n}));
                                                next[n] = std::max(next[n], open);
                                            }
                                reachable = std::move(next);
                            }
                            route_aperture = std::min(route_aperture, reachable.contains(b) ? reachable.at(b) : 0.);
                        } while (std::next_permutation(axes.begin(), axes.end()));
                        if (!(route_aperture > 0.))
                            continue;
                        V direction{};
                        double length2 = 0.;
                        int axis = 0;
                        for (int d = 0; d < 3; ++d) {
                            direction[d] = nodes[b].center[d] - nodes[a].center[d];
                            length2 += direction[d] * direction[d];
                            if (std::abs(direction[d]) > std::abs(direction[axis]))
                                axis = d;
                        }
                        const double length = std::sqrt(length2);
                        for (auto& v : direction)
                            v /= length;
                        const double weight = k == 2 ? 4. / 105. : 9. / 280.;
                        const auto h = metric(a, b);
                        const double vmax = std::max({h[0] * h[0], h[1] * h[1], h[2] * h[2]}),
                                     vol = h[0] * h[1] * h[2];
                        // A conservative coarse closure: the diagonal must
                        // not bypass a narrow Cartesian aperture at full area.
                        const double area = vol / length * route_aperture;
                        const double quadrature = 6. * weight * length2 / (k * vmax);
                        const auto name = id + "-diagonal-" + std::to_string(added++);
                        channels.push_back({{"id", name},
                                            {"kind", "passage"},
                                            {"from", nodes[a].id},
                                            {"to", nodes[b].id},
                                            {"area_m2", area},
                                            {"stencil_weight", quadrature},
                                            {"opening_pressure_pa", 0},
                                            {"discharge_coefficient", cd},
                                            {"mixing_axis", axis},
                                            {"mixing_length_m", length},
                                            {"inertial_length_m", length},
                                            {"flow_direction", direction}});
                        out["metadata"]["gas_stencil_links"][name] = {
                            {"kind", "diagonal"}, {"path_open", true}, {"angular_weight", weight},
                            {"route_open_fraction", route_aperture}};
                    }
                }
    }
    auto& report = out["metadata"]["resolved_gas_meshes"][id];
    report["neighborhood"] = 26;
    report["diagonal_passages"] = added;
    report["passages"] = report.at("passages").get<int>() + added;
    report["diagonal_obstacle_rule"] = "all-shortest-face-paths-and-fluid-line-of-sight";
}
