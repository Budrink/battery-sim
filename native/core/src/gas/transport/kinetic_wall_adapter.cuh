// Included by cuda_gas_transport.cu after DeviceArray. Boundary work is a
// separate, transactional operator, shared by graph and Kawasaki transport.

namespace {
namespace gk = gas_kinetic;
struct WallRecord {
    int gas = -1, solid = -1, opening_begin = 0, opening_end = 0;
    gk::Surface surface;
};
struct WallOpening {
    int channel;
    double fraction;
};
struct WallMaterial {
    double capacity, fraction;
    HeatCapacityLaw law;
    ConversionLaw conversion;
    int gas = -1;
};
struct WallHistory {
    gk::EventClock clock;
    gk::SurfaceLedger cumulative;
};
__global__ void impact_streams(int count, const kg::Edge* edges, const kg::Node* nodes,
                               const gas_direction::Direction* directions, gas_direction::Memory* memory,
                               const int* offsets, const WallRecord* records, const WallOpening* openings,
                               const GasChannelState* channels, WallHistory* history,
                               gk::SurfaceLedger* ledgers, double* mixing_heat, DeviceScalar dt_input,
                               unsigned long long seed, int* error) {
    const double dt = dt_input;
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= count || *error)
        return;
    auto& m = memory[e];
    const auto& edge = edges[e];
    const double area = channels[e].open ? channels[e].effective_area_m2 : 0.;
    if (!(m.kinetic_j > 0. && area > 0. && m.flow_kg_s != 0.))
        return;
    const int receiver = m.flow_kg_s > 0. ? edge.b : edge.a;
    const double sign = m.flow_kg_s > 0. ? 1. : -1.;
    const auto& d = directions[e];
    const gk::Vector incoming{sign * d.x, sign * d.y, sign * d.z};
    gk::Vector direction =
        m.arrival_owner == receiver ? gk::Vector{m.arrival_x, m.arrival_y, m.arrival_z} : incoming;
    const double rho =
        .5 * (nodes[edge.a].mass / nodes[edge.a].volume + nodes[edge.b].mass / nodes[edge.b].volume);
    const double mass = rho * area * d.length_m;
    const double before = m.kinetic_j;
    // Replacement of a well-mixed terminal stream uses accepted throughput,
    // not numerical-step count or a fitted memory lifetime. Mixing two
    // directions dissipates their relative K back into the receiving gas.
    const double retain = exp(-fabs(m.face_flow_kg_s) * dt / mass);
    direction = gk::add(gk::scale(direction, retain), gk::scale(incoming, 1. - retain));
    gk::Parcel parcel{mass, gk::scale(direction, sqrt(2. * mass * before)), 0.};
    mixing_heat[e] += fmax(0., before - gk::kinetic_energy(parcel));
    double remaining = dt;
    auto& h = history[e];
    if (!h.clock.initialized) {
        h.clock.hazard = -log(kg::uniform(kg::mix(seed), e, h.clock.events, 0));
        h.clock.initialized = true;
    }
    const auto surface = [&](int j) {
        auto s = records[j].surface;
        double open = 0.;
        for (int k = records[j].opening_begin; k < records[j].opening_end; ++k)
            open += openings[k].fraction * fmin(1., fmax(0., channels[openings[k].channel].opening_fraction));
        s.blocked_area_m2 *= fmax(0., 1. - open);
        return s;
    };
    for (unsigned attempt = 0; remaining > 0.; ++attempt) {
        if (attempt == 200000) {
            atomicMax(error, 37);
            return;
        }
        const auto velocity = gk::scale(parcel.momentum, 1. / mass);
        double rate = 0.;
        for (int j = offsets[e]; j < offsets[e + 1]; ++j)
            if (records[j].gas == receiver) {
                const auto s = surface(j);
                rate += gk::impact_rate(velocity, s.inward_normal, s.blocked_area_m2, nodes[receiver].volume);
            }
        const auto serial = h.clock.events;
        const double wait = gk::consume_clock(h.clock, rate, remaining);
        if (wait < 0.)
            break;
        remaining -= wait;
        double pick = kg::uniform(kg::mix(seed), e, serial, 1) * rate;
        int hit = -1;
        for (int j = offsets[e]; j < offsets[e + 1]; ++j)
            if (records[j].gas == receiver) {
                const auto s = surface(j);
                const double r =
                    gk::impact_rate(velocity, s.inward_normal, s.blocked_area_m2, nodes[receiver].volume);
                if (r > 0.)
                    hit = j;
                if (r > 0. && (pick -= r) <= 0.)
                    break;
            }
        if (hit < 0) {
            atomicMax(error, 37);
            return;
        }
        const auto s = surface(hit);
        const auto event = gk::wall_event(
            parcel, s.inward_normal, gk::sampled_loss(s.loss_mean, kg::uniform(kg::mix(seed), e, serial, 2)));
        ledgers[hit].heat_j += event.heat_to_wall;
        ledgers[hit].impulse = gk::add(ledgers[hit].impulse, event.wall_impulse);
        h.cumulative.heat_j += event.heat_to_wall;
        h.cumulative.impulse = gk::add(h.cumulative.impulse, event.wall_impulse);
        h.clock.hazard = -log(kg::uniform(kg::mix(seed), e, h.clock.events, 0));
    }
    m.kinetic_j = gk::kinetic_energy(parcel);
    m.flow_kg_s *= sqrt(m.kinetic_j / before);
    const double norm = sqrt(gk::dot(parcel.momentum, parcel.momentum));
    direction = norm > 0. ? gk::scale(parcel.momentum, 1. / norm) : incoming;
    m.arrival_x = direction.x;
    m.arrival_y = direction.y;
    m.arrival_z = direction.z;
    m.arrival_owner = receiver;
}
__global__ void gather_impact_heat(int solids, const int* offsets, const int* ids,
                                   const gk::SurfaceLedger* heat, const WallMaterial* materials,
                                   ThermalState* solid, kg::Node* nodes) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= solids)
        return;
    double q = 0.;
    for (int j = offsets[i]; j < offsets[i + 1]; ++j)
        q += heat[ids[j]].heat_j;
    if (q == 0.)
        return;
    const auto& c = materials[i];
    if (c.gas >= 0) {
        nodes[c.gas].energy += q;
        return;
    }
    auto& s = solid[i];
    s.stored_energy_j += q;
    if (c.conversion.enabled) {
        const double cap = conversion_capacity(c.conversion, s, c.capacity, c.fraction);
        s.temperature_k += q / cap;
    } else
        s.temperature_k = thermal_temperature(c.law, c.capacity, s.stored_energy_j, s.damage);
}
__global__ void gather_stream_mixing(int count, const int* offsets, const int* edges,
                                     const gas_direction::Memory* memory, const double* heat,
                                     kg::Node* nodes) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    double q = 0.;
    for (int j = offsets[i]; j < offsets[i + 1]; ++j) {
        const int e = edges[j];
        if (memory[e].arrival_owner == i)
            q += heat[e];
    }
    nodes[i].energy += q;
}
struct WallAdapter {
    DeviceArray<WallRecord> records;
    DeviceArray<WallOpening> openings;
    DeviceArray<int> offsets, solid_offsets, solid_ids;
    DeviceArray<WallMaterial> materials;
    DeviceArray<WallHistory> committed, candidate;
    DeviceArray<gk::SurfaceLedger> heat;
    DeviceArray<double> mixing_heat;
    std::string geometry;
    struct Layout {
        std::vector<WallRecord> records;
        std::vector<WallOpening> openings;
        std::vector<int> offsets{0}, solid_offsets{0}, solid_ids;
        std::vector<WallMaterial> materials;
        int edges = 0;
    };
    static Layout layout(const Scenario& s, const ThermalMesh& mesh, const MassMesh& mass) {
        Layout l;
        l.edges = s.gas_channels.size();
        std::vector<std::vector<int>> bygas(s.gas_compartments.size()), bysolid(mesh.volumes.size());
        for (int j = 0; j < int(mesh.gas_patches.size()); ++j) {
            const auto& p = mesh.gas_patches[j];
            if (p.channel < 0 && p.surface_area_m2 > 0.)
                bygas[p.compartment].push_back(j);
        }
        std::vector<std::vector<WallRecord>> surfaces(bygas.size());
        for (int gas = 0; gas < int(bygas.size()); ++gas) {
            for (int j : bygas[gas]) {
                const auto& p = mesh.gas_patches[j];
                const auto& v = mesh.volumes[p.volume];
                if (s.cells[v.object].isothermal)
                    throw std::runtime_error("Kinetic wall needs a finite-temperature surface");
                WallRecord r;
                r.gas = gas;
                r.solid = p.volume;
                r.surface = {
                    {-p.solid_outward_normal.x, -p.solid_outward_normal.y, -p.solid_outward_normal.z},
                    p.surface_area_m2,
                    s.gas_model.diagnostic_wall_loss_mean};
                if (fabs(gk::dot(r.surface.inward_normal, r.surface.inward_normal) - 1.) > 1e-10)
                    throw std::runtime_error("Kinetic wall needs an oriented unit surface normal");
                r.opening_begin = l.openings.size();
                for (int k = 0; k < int(s.gas_channels.size()); ++k) {
                    const auto& c = s.gas_channels[k];
                    if (c.internal || c.passage || c.shell_object != v.object ||
                        (c.from != gas && c.to != gas))
                        continue;
                    if (c.shell_thermal_volume >= 0 &&
                        mesh.object_offsets[v.object] + c.shell_thermal_volume != p.volume)
                        continue;
                    const auto port = std::find_if(s.ports.begin(), s.ports.end(),
                                                   [&](const auto& a) { return a.id == c.port_id; });
                    if (port == s.ports.end())
                        throw std::runtime_error("Kinetic wall aperture port missing");
                    const double cosine = port->normal.x * p.solid_outward_normal.x +
                                          port->normal.y * p.solid_outward_normal.y +
                                          port->normal.z * p.solid_outward_normal.z;
                    if (fabs(cosine) < .999)
                        continue;
                    double total_area = 0.;
                    for (int other : bygas[gas]) {
                        const auto& a = mesh.gas_patches[other];
                        if (mesh.volumes[a.volume].object != v.object ||
                            (c.shell_thermal_volume >= 0 && a.volume != p.volume))
                            continue;
                        const double alignment = a.solid_outward_normal.x * p.solid_outward_normal.x +
                                                 a.solid_outward_normal.y * p.solid_outward_normal.y +
                                                 a.solid_outward_normal.z * p.solid_outward_normal.z;
                        if (alignment > .999)
                            total_area += a.surface_area_m2;
                    }
                    l.openings.push_back({k, c.area_m2 / total_area});
                }
                r.opening_end = l.openings.size();
                surfaces[gas].push_back(r);
            }
        }
        for (const auto& e : s.gas_channels) {
            for (int gas : {e.from, e.to})
                if (gas >= 0)
                    for (const auto& r : surfaces[gas]) {
                        bysolid[r.solid].push_back(l.records.size());
                        l.records.push_back(r);
                    }
            l.offsets.push_back(l.records.size());
        }
        for (int i = 0; i < int(mesh.volumes.size()); ++i) {
            const auto& v = mesh.volumes[i];
            const auto& c = s.cells[v.object];
            WallMaterial m{v.capacity_j_per_k, v.capacity_j_per_k / c.heat_capacity_j_per_k,
                           c.heat_capacity_law, c.conversion, -1};
            for (int g = 0; g < int(mass.bindings.size()); ++g)
                if (mass.bindings[g].thermal_volume == i)
                    m.gas = g;
            l.materials.push_back(m);
            l.solid_ids.insert(l.solid_ids.end(), bysolid[i].begin(), bysolid[i].end());
            l.solid_offsets.push_back(l.solid_ids.size());
        }
        return l;
    }
    explicit WallAdapter(const Layout& l)
        : records(l.records.size()), openings(l.openings.size()), offsets(l.offsets.size()),
          solid_offsets(l.solid_offsets.size()), solid_ids(l.solid_ids.size()), materials(l.materials.size()),
          committed(l.edges), candidate(l.edges), heat(l.records.size()), mixing_heat(l.edges) {
        records.upload(l.records);
        openings.upload(l.openings);
        offsets.upload(l.offsets);
        solid_offsets.upload(l.solid_offsets);
        solid_ids.upload(l.solid_ids);
        materials.upload(l.materials);
        nlohmann::json g = nlohmann::json::array();
        for (const auto& r : l.records)
            g.push_back({r.gas, r.solid, r.surface.inward_normal.x, r.surface.inward_normal.y,
                         r.surface.inward_normal.z, r.surface.blocked_area_m2, r.surface.loss_mean,
                         r.opening_begin, r.opening_end});
        for (const auto& o : l.openings)
            g.push_back({o.channel, o.fraction});
        geometry = g.dump();
        reset();
    }
    void reset() {
        committed.upload(std::vector<WallHistory>(committed.n));
        candidate.upload(std::vector<WallHistory>(candidate.n));
    }
    void prepare() {
        if (committed.n)
            checked(cudaMemcpyAsync(candidate.p, committed.p, committed.n * sizeof(WallHistory),
                                    cudaMemcpyDeviceToDevice));
    }
    void advance(kg::Node* nodes, const kg::Edge* edges, const gas_direction::Direction* directions,
                 gas_direction::Memory* memory, GasChannelState* channels, ThermalState* solid, int count,
                 const int* adjacency_offsets, const int* adjacency, DeviceScalar dt, unsigned long long seed,
                 int* error) {
        if (!committed.n)
            return;
        if (heat.n)
            checked(cudaMemsetAsync(heat.p, 0, heat.n * sizeof(gk::SurfaceLedger)));
        checked(cudaMemsetAsync(mixing_heat.p, 0, mixing_heat.n * sizeof(double)));
        impact_streams<<<(committed.n + 127) / 128, 128>>>(
            committed.n, edges, nodes, directions, memory, offsets.p, records.p, openings.p, channels,
            candidate.p, heat.p, mixing_heat.p, dt, seed, error);
        if (materials.n)
            gather_impact_heat<<<(materials.n + 127) / 128, 128>>>(materials.n, solid_offsets.p, solid_ids.p,
                                                                   heat.p, materials.p, solid, nodes);
        if (count)
            gather_stream_mixing<<<(count + 127) / 128, 128>>>(count, adjacency_offsets, adjacency, memory,
                                                               mixing_heat.p, nodes);
    }
    std::vector<WallHistory> state() const {
        std::vector<WallHistory> h(committed.n);
        if (h.size())
            checked(
                cudaMemcpy(h.data(), committed.p, h.size() * sizeof(WallHistory), cudaMemcpyDeviceToHost));
        return h;
    }
};
} // namespace
