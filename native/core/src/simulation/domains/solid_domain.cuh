#pragma once

// Layer 4 (Bench State — Solid/Thermal Domain):
// Owns GPU thermal topology, material tables, committed/candidate solid fields
// (state_a/state_b, edge_state/edge_next), and optional Kawasaki local-heat
// coloring state. Zero runtime overhead over flat arrays.

struct SolidDomain {
    // --- Immutable topology & constitutive tables ---
    gpu::DeviceBuffer<DeviceVolume> volumes;
    gpu::DeviceBuffer<DeviceLink> links;
    std::unique_ptr<gpu::DeviceBuffer<ConnectivityLaw>> laws;
    gpu::DeviceBuffer<Material> materials;
    std::vector<Material> reference_materials;
    gpu::DeviceBuffer<int> offsets, adjacency, object_offsets, interface_offsets, interface_ids;
    gpu::DeviceBuffer<double> constant_g;
    gpu::DeviceBuffer<int> profile_offsets;
    std::unique_ptr<gpu::DeviceBuffer<ProfilePoint>> profile_points;
    std::array<std::unique_ptr<gpu::DeviceBuffer<int>>, 4> edge_ids;
    std::unique_ptr<gpu::DeviceBuffer<int>> conversion_ids, legacy_ids;
    std::unique_ptr<gpu::DeviceBuffer<int>> shared_short_ids;
    std::unique_ptr<gpu::DeviceBuffer<double>> shared_short_reserve;
    std::unique_ptr<gpu::DeviceBuffer<int>> film_aging_ids;
    bool has_volatile = false;
    bool has_residue_oxidation = false;
    bool has_isothermal = false;
    bool has_spatial = false;

    // --- Committed state (a) & disposable candidate/scratch buffers (b) ---
    gpu::DeviceBuffer<ThermalState> state_a, state_b, local_state;
    gpu::DeviceBuffer<InterfaceState> edge_state, edge_next, macro_edges;
    gpu::DeviceBuffer<CellState> macro_cells;
    gpu::DeviceBuffer<double> local_heat, flux;
    gpu::DeviceBuffer<GasTransfer> source_transfer;

    // --- Local MC / subcycled conduction coloring state ---
    bool thermal_mc = false;
    bool local_heat_transport = false;
    bool curved_heat_transport = false;
    double thermal_step_limit = 1e300;
    gpu::DeviceBuffer<double> external_cfl{1};
    std::uint64_t heat_seed = 20261110, heat_sequence = 0;
    std::unique_ptr<gpu::DeviceBuffer<HeatEndpoint>> heat_nodes;
    std::unique_ptr<gpu::DeviceBuffer<double>> heat_observation_dt;
    std::unique_ptr<gpu::DeviceBuffer<int>> heat_node_ids, heat_edge_ids, heat_device_offsets;
    int heat_sweep_blocks = 0;
    std::vector<int> heat_color_offsets;

    SolidDomain(const Scenario& s, const ThermalMesh& m)
        : volumes(m.volumes.size()),
          links(m.links.size()),
          materials(s.cells.size()),
          offsets(m.adjacency_offsets.size()),
          adjacency(m.adjacency_links.size()),
          object_offsets(m.object_offsets.size()),
          interface_offsets(m.interface_offsets.size()),
          interface_ids(m.interface_links.size()),
          constant_g(m.links.size()),
          profile_offsets(s.boundaries.size() + 1),
          state_a(m.volumes.size()),
          state_b(m.volumes.size()),
          local_state(m.volumes.size()),
          edge_state(m.links.size()),
          edge_next(m.links.size()),
          macro_edges(s.interfaces.size()),
          macro_cells(s.cells.size()),
          local_heat(m.volumes.size()),
          flux(m.links.size()),
          source_transfer(m.volumes.size()) {}

    void commit() noexcept {
        if (thermal_mc)
            ++heat_sequence;
        state_a.swap_device_pointer(state_b);
        edge_state.swap_device_pointer(edge_next);
    }
};
