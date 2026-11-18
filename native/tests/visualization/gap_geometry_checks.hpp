#pragma once

// The exact fragments, not the enclosing bbox, determine connectivity/area.
double shared_fluid_face(const nlohmann::json& a, const nlohmann::json& b, int axis) {
    const double ah = a["high_m"][axis], al = a["low_m"][axis];
    const double bh = b["high_m"][axis], bl = b["low_m"][axis];
    if (std::abs(ah - bl) > 1e-12 && std::abs(bh - al) > 1e-12)
        return 0.;
    double area = 1.;
    for (int d = 0; d < 3; ++d)
        if (d != axis)
            area *= std::max(0., std::min(a["high_m"][d].get<double>(), b["high_m"][d].get<double>()) -
                                     std::max(a["low_m"][d].get<double>(), b["low_m"][d].get<double>()));
    return area;
}

void connected_cut_cell_checks(const nlohmann::json& compiled) {
    const auto& boxes = compiled["metadata"]["gas_volume_geometry"];
    const auto scene = battery::scenario_from_json(compiled);
    for (const auto& [id, b] : boxes.items()) {
        const auto& fragments = b["fluid_fragments"];
        std::vector<bool> reached(fragments.size(), false);
        require(!reached.empty(), "Empty free-gas component");
        reached[0] = true;
        for (std::size_t pass = 0; pass < fragments.size(); ++pass)
            for (std::size_t i = 0; i < fragments.size(); ++i)
                if (reached[i])
                    for (std::size_t j = 0; j < fragments.size(); ++j)
                        for (int d = 0; d < 3; ++d)
                            if (shared_fluid_face(fragments[i], fragments[j], d) > 1e-16)
                                reached[j] = true;
        require(std::all_of(reached.begin(), reached.end(), [](bool v) { return v; }),
                "Disconnected cavities were collapsed through a solid barrier");
        double volume = 0.;
        std::array<double, 3> moment{};
        for (const auto& f : fragments) {
            double v = 1.;
            for (int d = 0; d < 3; ++d)
                v *= f["high_m"][d].get<double>() - f["low_m"][d].get<double>();
            volume += v;
            for (int d = 0; d < 3; ++d)
                moment[d] += v * .5 * (f["high_m"][d].get<double>() + f["low_m"][d].get<double>());
        }
        require(std::abs(volume - b["free_volume_m3"].get<double>()) < 1e-15, "Cut-cell volume changed");
        const auto gas = std::find_if(scene.gas_compartments.begin(), scene.gas_compartments.end(),
                                      [&](const auto& g) { return g.id == id; });
        require(gas != scene.gas_compartments.end() && std::abs(gas->volume_m3 - volume) < 1e-15,
                "Solver uses support/bounding-box volume instead of actual free volume");
        require(b["void_fraction"].get<double>() > 0 && b["void_fraction"].get<double>() <= 1 + 1e-12,
                "Invalid void fraction");
        for (int d = 0; d < 3; ++d)
            require(std::abs(moment[d] / volume - b["fluid_centroid_m"][d].get<double>()) < 1e-12,
                    "Cut-cell centroid is not volume weighted");
    }
    for (const auto& ch : scene.gas_channels) {
        if (ch.from < 0 || ch.to < 0)
            continue;
        const auto a = scene.gas_compartments[ch.from].id, b = scene.gas_compartments[ch.to].id;
        if (!boxes.contains(a) || !boxes.contains(b))
            continue;
        if (compiled["metadata"].contains("gas_stencil_links") &&
            compiled["metadata"]["gas_stencil_links"].contains(ch.id) &&
            compiled["metadata"]["gas_stencil_links"][ch.id]["kind"] == "diagonal")
            continue;
        require(boxes[a]["lattice_index"] != boxes[b]["lattice_index"],
                "Connected fragments remain separate reservoirs within one lattice cell");
        double area = 0.;
        for (const auto& fa : boxes[a]["fluid_fragments"])
            for (const auto& fb : boxes[b]["fluid_fragments"])
                area += shared_fluid_face(fa, fb, ch.mixing_axis);
        require(area > 0 && std::abs(area - ch.area_m2) < 1e-12,
                "Passage area does not match unobstructed shared faces");
        const auto& ba = boxes[a];
        double full = 1.;
        for (int d = 0; d < 3; ++d)
            if (d != ch.mixing_axis)
                full *= ba["high_m"][d].get<double>() - ba["low_m"][d].get<double>();
        require(area <= full + 1e-12, "Open area exceeds full face");
        const auto& aperture = compiled["metadata"]["gas_face_apertures"][ch.id];
        require(std::abs(aperture["open_fraction"].get<double>() - area / full) < 1e-12,
                "Open-face fraction is inconsistent with the actual passage area");
    }
    for (auto a = boxes.begin(); a != boxes.end(); ++a)
        for (auto b = std::next(a); b != boxes.end(); ++b)
            if ((*a)["lattice_index"] == (*b)["lattice_index"])
                for (const auto& fa : (*a)["fluid_fragments"])
                    for (const auto& fb : (*b)["fluid_fragments"])
                        for (int d = 0; d < 3; ++d)
                            require(shared_fluid_face(fa, fb, d) < 1e-16, "Unmerged connected cavity");
}

void gap_geometry_checks(const nlohmann::json& doc) {
    const auto bare = battery::delete_element(doc, "ISS-B05-B06");
    const auto original = battery::compile_experiment(doc);
    for (double dx : {.04, .02, .01}) {
        auto input = bare;
        input["assembly"]["gas_meshes"]["case"]["maximum_cell_size_m"] = dx;
        const auto compiled = battery::compile_experiment(input);
        connected_cut_cell_checks(compiled);
        require(std::abs(compiled["metadata"]["resolved_gas_meshes"]["case"]["free_volume_m3"].get<double>() -
                         original["metadata"]["resolved_gas_meshes"]["case"]["free_volume_m3"].get<double>() -
                         .002 * .022 * .042) < 1e-12,
                "Deleted pad leaves an incorrect gas volume");
    }
}
