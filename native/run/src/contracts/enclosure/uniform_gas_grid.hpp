#pragma once

// Uniform background lattice with exact solid subtraction. Connected free
// fragments in a slot form one reservoir; a sealed wall keeps them separate.
// The solver receives FREE volumes and OPEN areas, never support-box volumes.
struct UniformGasGrid {
    std::vector<Box> fragments;
    std::vector<int> voxel;
    std::vector<Box> supports;
    std::array<int, 3> divisions{};
    std::array<std::vector<double>, 3> planes;
};

UniformGasGrid uniform_gas_grid(const Box& enclosure, const Scenario& scene, double step) {
    UniformGasGrid result;
    for (const auto& cell : scene.cells)
        if (cell.orientation_xyzw != std::array<double, 4>{0, 0, 0, 1})
            fail("gas_mesh", "Rotated solids require a different mesher");
    for (int d = 0; d < 3; ++d) {
        const double count = std::ceil((enclosure.hi[d] - enclosure.lo[d]) / step - 1e-9);
        if (count > 5000)
            fail("gas_mesh", "Too many uniform cells along an axis");
        result.divisions[d] = std::max(1, int(count));
        auto& planes = result.planes[d];
        for (int k = 0; k <= result.divisions[d]; ++k)
            planes.push_back(enclosure.lo[d] + (enclosure.hi[d] - enclosure.lo[d]) * k / result.divisions[d]);
    }
    const auto& n = result.divisions;
    if (double(n[0]) * n[1] * n[2] > 5000)
        fail("gas_mesh", "Too many uniform gas cells (limit 5000)");
    for (int z = 0; z < n[2]; ++z)
        for (int y = 0; y < n[1]; ++y)
            for (int x = 0; x < n[0]; ++x) {
                const int ijk[]{x, y, z};
                Box support;
                for (int d = 0; d < 3; ++d) {
                    support.lo[d] = result.planes[d][ijk[d]];
                    support.hi[d] = result.planes[d][ijk[d] + 1];
                }
                const int slot = int(result.supports.size());
                result.supports.push_back(support);
                std::vector<Box> free{support};
                for (const auto& solid : scene.cells) {
                    std::vector<Box> next;
                    for (const auto& part : free)
                        subtract(part, box(solid), next);
                    free = std::move(next);
                }
                for (const auto& part : free) {
                    result.fragments.push_back(part);
                    result.voxel.push_back(slot);
                }
                if (result.fragments.size() > 12000)
                    fail("gas_mesh", "Too many obstacle fragments (limit 12000)");
            }
    return result;
}

// Collapse only connected components inside each background slot. This is
// the coarse mixing approximation; never merge through a sealed thin sheet.
void merge_uniform_gas(J& out, const UniformGasGrid& grid, const std::string& id) {
    const auto name = [&](int i) { return id + "-air-" + std::to_string(i); };
    auto& net = out["gas_network"];
    std::map<std::string, int> index;
    std::vector<int> parent(grid.fragments.size());
    auto fluid_bounds = grid.fragments;
    for (int i = 0; i < int(parent.size()); ++i) {
        parent[i] = i;
        index[name(i)] = i;
    }
    const auto root = [&](int i) {
        while (parent[i] != i)
            i = parent[i];
        return i;
    };
    for (const auto& ch : net["channels"]) {
        auto a = index.find(ch.at("from")), b = index.find(ch.at("to"));
        if (a == index.end() || b == index.end() || grid.voxel[a->second] != grid.voxel[b->second])
            continue;
        const int ra = root(a->second), rb = root(b->second);
        if (ra == rb)
            continue;
        const auto& ba = fluid_bounds[ra];
        const auto& bb = fluid_bounds[rb];
        Box joined;
        for (int d = 0; d < 3; ++d) {
            joined.lo[d] = std::min(ba.lo[d], bb.lo[d]);
            joined.hi[d] = std::max(ba.hi[d], bb.hi[d]);
        }
        parent[rb] = ra;
        fluid_bounds[ra] = joined;
    }
    std::vector<double> fluid_volume(parent.size(), 0.);
    std::vector<V> fluid_centroid(parent.size(), V{});
    for (int i = 0; i < int(parent.size()); ++i) {
        const int r = root(i);
        const double v = volume(grid.fragments[i]);
        fluid_volume[r] += v;
        for (int d = 0; d < 3; ++d)
            fluid_centroid[r][d] += v * center(grid.fragments[i])[d];
    }
    for (int i = 0; i < int(parent.size()); ++i)
        if (fluid_volume[i] > 0)
            for (int d = 0; d < 3; ++d)
                fluid_centroid[i][d] /= fluid_volume[i];
    std::map<int, int> compact;
    std::map<std::string, std::string> remap;
    std::map<std::string, J> merged;
    auto& geometry = out["metadata"]["gas_volume_geometry"];
    for (int i = 0; i < int(parent.size()); ++i) {
        const int r = root(i);
        if (!compact.contains(r))
            compact[r] = int(compact.size());
        remap[name(i)] = name(compact.at(r));
        geometry.erase(name(i));
    }
    J nodes = J::array();
    for (const auto& old : net["compartments"]) {
        const auto key = old.at("id").get<std::string>();
        if (!remap.contains(key)) {
            nodes.push_back(old);
            continue;
        }
        const auto target = remap.at(key);
        const int i = index.at(key), slot = grid.voxel[i];
        if (!merged.contains(target)) {
            merged[target] = old;
            merged[target]["id"] = target;
            const auto& support = grid.supports[slot];
            geometry[target] = {{"low_m", support.lo},
                                {"high_m", support.hi},
                                {"fluid_low_m", fluid_bounds[root(i)].lo},
                                {"fluid_high_m", fluid_bounds[root(i)].hi},
                                {"fluid_centroid_m", fluid_centroid[root(i)]},
                                {"support_volume_m3", volume(support)},
                                {"free_volume_m3", fluid_volume[root(i)]},
                                {"void_fraction", fluid_volume[root(i)] / volume(support)},
                                {"lattice_index", slot},
                                {"fluid_fragments", J::array()}};
        } else {
            for (const char* field : {"volume_m3", "initial_mass_kg", "initial_chemical_j"})
                if (old.contains(field))
                    merged[target][field] =
                        merged[target].at(field).get<double>() + old.at(field).get<double>();
            if (old.contains("ambient_boundary")) {
                if (!merged[target].contains("ambient_boundary"))
                    merged[target]["ambient_boundary"] = old.at("ambient_boundary");
                else {
                    auto& dst = merged[target]["ambient_boundary"];
                    const auto& src = old.at("ambient_boundary");
                    const double a0 = dst.at("area_m2").get<double>();
                    const double a1 = src.at("area_m2").get<double>();
                    const double asum = a0 + a1;
                    if (asum > 0.) {
                        dst["pressure_pa"] =
                            (dst.at("pressure_pa").get<double>() * a0 + src.at("pressure_pa").get<double>() * a1) /
                            asum;
                        dst["temperature_k"] =
                            (dst.at("temperature_k").get<double>() * a0 + src.at("temperature_k").get<double>() * a1) /
                            asum;
                        dst["oxidizer_mass_fraction"] =
                            (dst.at("oxidizer_mass_fraction").get<double>() * a0 +
                             src.at("oxidizer_mass_fraction").get<double>() * a1) /
                            asum;
                        const double r0 = dst.value("relief_pressure_pa", 0.);
                        const double r1 = src.value("relief_pressure_pa", 0.);
                        if (r0 > 0. && r1 > 0.)
                            dst["relief_pressure_pa"] = std::min(r0, r1);
                        else if (r0 > 0. || r1 > 0.)
                            dst["relief_pressure_pa"] = 0.;
                        const double b0 = dst.value("buoyancy_exchange_coefficient", 0.);
                        const double b1 = src.value("buoyancy_exchange_coefficient", 0.);
                        if (b0 > 0. || b1 > 0.) {
                            dst["buoyancy_exchange_coefficient"] = (b0 * a0 + b1 * a1) / asum;
                            const double l0 = dst.value("buoyancy_length_m", 0.);
                            const double l1 = src.value("buoyancy_length_m", 0.);
                            dst["buoyancy_length_m"] = (l0 * a0 + l1 * a1) / asum;
                        }
                    }
                    dst["area_m2"] = asum;
                }
            }
        }
        geometry[target]["fluid_fragments"].push_back(
            {{"low_m", grid.fragments[i].lo}, {"high_m", grid.fragments[i].hi}});
    }
    for (const auto& [key, node] : merged)
        nodes.push_back(node);
    net["compartments"] = std::move(nodes);
    J channels = J::array();
    std::map<std::pair<std::string, std::string>, std::size_t> passages;
    for (auto ch : net["channels"]) {
        const auto old_a = ch.at("from").get<std::string>(), old_b = ch.at("to").get<std::string>();
        const bool internal = remap.contains(old_a) && remap.contains(old_b);
        for (const char* end : {"from", "to"})
            if (remap.contains(ch.at(end)))
                ch[end] = remap.at(ch.at(end));
        if (ch.at("from") == ch.at("to"))
            continue;
        if (internal) {
            const auto key = std::make_pair(ch.at("from").get<std::string>(), ch.at("to").get<std::string>());
            const int axis = ch.at("mixing_axis");
            const auto& a = fluid_centroid[root(index.at(old_a))];
            const auto& b = fluid_centroid[root(index.at(old_b))];
            const double length = std::abs(a[axis] - b[axis]);
            ch["mixing_length_m"] = length;
            ch["inertial_length_m"] = length;
            V direction{};
            direction[axis] = b[axis] >= a[axis] ? 1. : -1.;
            ch["flow_direction"] = direction;
            if (passages.contains(key)) {
                auto& previous = channels[passages.at(key)];
                previous["area_m2"] = previous.at("area_m2").get<double>() + ch.at("area_m2").get<double>();
                continue;
            }
            passages[key] = channels.size();
        }
        channels.push_back(ch);
    }
    net["channels"] = std::move(channels);
    // Store the compromise explicitly for inspection. area_m2 already is
    // A_open = A_face * open_fraction; do NOT multiply Cd or S by it again.
    auto& apertures = out["metadata"]["gas_face_apertures"];
    for (const auto& [ends, index] : passages) {
        const auto& ch = net["channels"][index];
        const auto& support = geometry.at(ends.first);
        const int axis = ch.at("mixing_axis");
        double full = 1.;
        for (int d = 0; d < 3; ++d)
            if (d != axis)
                full *= support["high_m"][d].get<double>() - support["low_m"][d].get<double>();
        const double open = ch.at("area_m2");
        if (!(open > 0.) || open > full * (1. + 1e-9))
            fail("gas_mesh", "Invalid open face area after component merge");
        apertures[ch.at("id").get<std::string>()] = {
            {"full_area_m2", full}, {"open_area_m2", open}, {"open_fraction", open / full}};
    }
    for (auto& contact : net["thermal_contacts"])
        if (remap.contains(contact.at("compartment")))
            contact["compartment"] = remap.at(contact.at("compartment"));
    auto& report = out["metadata"]["resolved_gas_meshes"][id];
    report["cells"] = merged.size();
    report["passages"] = passages.size();
    report["layout"] = "uniform_masked";
    report["subvolume_merge"] = "connected_components";
    report["obstacle_mask"] = "exact_open_face_area";
    report["axis_planes_m"] = grid.planes;
    report["lattice_divisions"] = grid.divisions;
    report["lattice_slots"] = grid.supports.size();
    report["obstacle_fragments"] = grid.fragments.size();
}
