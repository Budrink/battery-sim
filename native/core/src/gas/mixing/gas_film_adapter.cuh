// Included in the CUDA mixture adapter's anonymous namespace.
// Film heat records have one writer, then one fixed-order gather per solid.
struct FilmLayout {
    std::vector<GasThermalPatch> patches;
    std::vector<int> gas_offsets{0}, gas_ids, solid_offsets{0}, solid_ids;
    std::vector<double> capacities;
    std::vector<int> schur_offsets, schur_columns, term_offsets{0};
    std::vector<GasFilmSchurTerm> terms;
    int nodes = 0;
    std::vector<int> color_offsets{0}, color_ids, star_offsets{0}, star_solids, patch_offsets{0}, patch_ids;
};
FilmLayout film_layout(const Scenario& s, const ThermalMesh& mesh, const MassMesh& mass) {
    FilmLayout l;
    l.nodes = s.gas_compartments.size();
    l.patches = mesh.gas_patches;
    std::vector<std::vector<int>> gr(l.nodes), sr(mesh.volumes.size());
    std::vector<bool> bound(mesh.volumes.size());
    for (const auto& b : mass.bindings)
        if (b.thermal_volume >= 0)
            bound[b.thermal_volume] = true;
    for (const auto& v : mesh.volumes)
        l.capacities.push_back(v.capacity_j_per_k);
    for (int i = 0; i < int(l.patches.size()); ++i) {
        const auto& p = l.patches[i];
        const auto& c = s.cells[mesh.volumes[p.volume].object];
        if (p.channel >= 0 || bound[p.volume] || mass.bindings[p.compartment].thermal_volume >= 0 ||
            c.conversion.enabled || c.heat_capacity_law.factor.count || c.runaway_energy_j > 0 ||
            c.isothermal)
            throw std::runtime_error("Coupled films need unbound gas and constant-capacity passive surfaces");
        gr[p.compartment].push_back(i);
        sr[p.volume].push_back(i);
    }
    for (const auto& row : gr) {
        l.gas_ids.insert(l.gas_ids.end(), row.begin(), row.end());
        l.gas_offsets.push_back(l.gas_ids.size());
    }
    for (const auto& row : sr) {
        l.solid_ids.insert(l.solid_ids.end(), row.begin(), row.end());
        l.solid_offsets.push_back(l.solid_ids.size());
    }
    // Color whole gas/surface stars, not individual patches. A solid can touch
    // several gas volumes, but never two stars in the same matching. Multiple
    // patches of one gas/solid pair are grouped before eliminating that solid.
    std::vector<std::vector<int>> used(sr.size()), colors;
    for (int gas = 0; gas < l.nodes; ++gas) {
        std::map<int, std::vector<int>> groups;
        for (int p : gr[gas]) groups[l.patches[p].volume].push_back(p);
        for (const auto& [solid, patches] : groups) {
            l.star_solids.push_back(solid);
            l.patch_ids.insert(l.patch_ids.end(), patches.begin(), patches.end());
            l.patch_offsets.push_back(l.patch_ids.size());
        }
        l.star_offsets.push_back(l.star_solids.size());
        if (groups.empty()) continue;
        int color = 0;
        const auto occupied = [&] {
            for (const auto& [solid, patches] : groups)
                if (std::find(used[solid].begin(), used[solid].end(), color) != used[solid].end()) return true;
            return false;
        };
        while (occupied()) ++color;
        if (color == int(colors.size())) colors.emplace_back();
        colors[color].push_back(gas);
        for (const auto& [solid, patches] : groups) used[solid].push_back(color);
    }
    for (const auto& color : colors) {
        l.color_ids.insert(l.color_ids.end(), color.begin(), color.end());
        l.color_offsets.push_back(l.color_ids.size());
    }
    // Many surface sectors connect the same pair of gas volumes. Combine
    // their coefficients, NOT their temperatures or physical contact areas.
    // Pathological high-degree surfaces retain the uncondensed fallback.
    std::size_t terms = 0;
    for (const auto& row : sr) terms += row.size() * row.size();
    if (terms <= 1000000) {
        std::vector<std::map<int, std::vector<GasFilmSchurTerm>>> rows(l.nodes);
        for (int v = 0; v < int(sr.size()); ++v)
            for (int p : sr[v]) for (int q : sr[v])
                rows[l.patches[p].compartment][l.patches[q].compartment].push_back({p,q,v});
        l.schur_offsets.push_back(0);
        for (const auto& row : rows) {
            for (const auto& [column, contributions] : row) {
                l.schur_columns.push_back(column);
                l.terms.insert(l.terms.end(), contributions.begin(), contributions.end());
                l.term_offsets.push_back(l.terms.size());
            }
            l.schur_offsets.push_back(l.schur_columns.size());
        }
    }
    return l;
}
// Surface resolution must not serialize all sectors touching one gas volume.
// Evaluate each independent contact in parallel, then reduce in the old order.
__global__ void import_film_conductance(int count, const __grid_constant__ GasFilmView view,
                                        const kg::Node* nodes,
                                        const __grid_constant__ kg::Settings settings) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const auto& p = view.patches[i];
    const auto& s = view.solid[p.volume];
    view.conductance[i] = gas_contact_conductance(p, kg::temperature(nodes[p.compartment], settings),
                                                  s.temperature_k, s.damage);
}
__global__ void import_films(int count, const __grid_constant__ GasFilmView view, const kg::Node* nodes,
                             const __grid_constant__ kg::Settings settings, GasFilmState* films) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    GasFilmState f;
    for (int j = view.offsets[i]; j < view.offsets[i + 1]; ++j) {
        const int id = view.ids[j], solid = view.patches[id].volume;
        const double g = view.conductance[id];
        f.conductance += g;
        f.wall_temperature += g * view.solid[solid].temperature_k;
        f.receiving_capacity += g * view.capacity[solid];
    }
    if (f.conductance > 0.) {
        f.wall_temperature /= f.conductance;
        f.receiving_capacity /= f.conductance;
    }
    films[i] = f;
}
__global__ void gather_film_heat(int count, const int* offsets, const int* ids, const double* heat,
                                 const double* capacity, ThermalState* solid) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count || offsets[i] == offsets[i + 1])
        return;
    double q = 0.;
    for (int j = offsets[i]; j < offsets[i + 1]; ++j)
        q += heat[ids[j]];
    solid[i].stored_energy_j += q;
    solid[i].temperature_k = solid[i].stored_energy_j / capacity[i];
}
struct FilmAdapter {
    DeviceArray<GasFilmState> states;
    DeviceArray<GasThermalPatch> patches;
    DeviceArray<int> gas_offsets, gas_ids, solid_offsets, solid_ids;
    DeviceArray<double> capacities, heat, conductance;
    DeviceArray<int> schur_offsets, schur_columns, term_offsets;
    DeviceArray<GasFilmSchurTerm> terms;
    DeviceArray<double> coefficients;
    DeviceArray<int> color_offsets, color_ids;
    DeviceArray<int> star_offsets, star_solids, patch_offsets, patch_ids;
    DeviceArray<double> star_coefficients;
    bool cache_schur = std::getenv("BATTERY_GAS_UNCACHED_FILMS") == nullptr;
    explicit FilmAdapter(const FilmLayout& l)
        : states(l.nodes), patches(l.patches.size()), gas_offsets(l.gas_offsets.size()),
          gas_ids(l.gas_ids.size()), solid_offsets(l.solid_offsets.size()), solid_ids(l.solid_ids.size()),
          capacities(l.capacities.size()), heat(l.patches.size()), conductance(l.patches.size()),
          schur_offsets(l.schur_offsets.size()), schur_columns(l.schur_columns.size()),
          term_offsets(l.term_offsets.size()), terms(l.terms.size()), coefficients(l.schur_columns.size()),
          color_offsets(l.color_offsets.size()), color_ids(l.color_ids.size()),
          star_offsets(l.star_offsets.size()), star_solids(l.star_solids.size()),
          patch_offsets(l.patch_offsets.size()), patch_ids(l.patch_ids.size()),
          star_coefficients(l.star_solids.size()) {
        patches.upload(l.patches);
        gas_offsets.upload(l.gas_offsets);
        gas_ids.upload(l.gas_ids);
        solid_offsets.upload(l.solid_offsets);
        solid_ids.upload(l.solid_ids);
        capacities.upload(l.capacities);
        schur_offsets.upload(l.schur_offsets); schur_columns.upload(l.schur_columns);
        term_offsets.upload(l.term_offsets); terms.upload(l.terms);
        color_offsets.upload(l.color_offsets); color_ids.upload(l.color_ids);
        star_offsets.upload(l.star_offsets); star_solids.upload(l.star_solids);
        patch_offsets.upload(l.patch_offsets); patch_ids.upload(l.patch_ids);
    }
    GasFilmView view(const ThermalState* solid) const {
        GasFilmView result{patches.p, gas_offsets.p, gas_ids.p, solid, capacities.p,
            heat.p, conductance.p, solid_offsets.p, solid_ids.p, int(capacities.n)};
        if (cache_schur && schur_offsets.n)
            result.schur = {schur_offsets.p, schur_columns.p, term_offsets.p, terms.p,
                            coefficients.p, int(coefficients.n)};
        result.stars = {star_offsets.p, star_solids.p, patch_offsets.p, patch_ids.p,
            color_offsets.p, color_ids.p, star_coefficients.p, int(color_offsets.n)-1};
        return result;
    }
    void prepare(const ThermalState* solid, const kg::Node* nodes, kg::Settings settings) {
        if (heat.n)
            checked(cudaMemsetAsync(heat.p, 0, heat.n * sizeof(double)));
        if (patches.n)
            import_film_conductance<<<(patches.n + 127) / 128, 128>>>(patches.n, view(solid), nodes,
                                                                      settings);
        if (states.n)
            import_films<<<(states.n + 127) / 128, 128>>>(states.n, view(solid), nodes, settings, states.p);
    }
    void gather(ThermalState* solid) {
        if (capacities.n)
            gather_film_heat<<<(capacities.n + 127) / 128, 128>>>(capacities.n, solid_offsets.p, solid_ids.p,
                                                                  heat.p, capacities.p, solid);
    }
};
