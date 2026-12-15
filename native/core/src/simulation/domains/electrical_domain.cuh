#pragma once

// Layer 4 (Bench State — Electrical Domain):
// Owns electrical mesh topology, conjugate-gradient potential workspace,
// drive profile tables, pack circuit matrices, and committed/candidate state.

struct ElectricalDomain {
    // --- Mesh & CG solver buffers ---
    ElectricalMesh mesh;
    gpu::DeviceBuffer<int> objects, edge_offsets, offsets, adjacency;
    gpu::DeviceBuffer<ElectricalEdge> edges;
    gpu::DeviceBuffer<double> g, sigma, diagonal, r, z, p, ap;

    // --- Committed state (a) & candidate buffers (b) ---
    gpu::DeviceBuffer<double> potential_a, potential_b, power;
    gpu::DeviceBuffer<ElectricalState> state_a, state_b;

    // --- Drive profiles & pack circuit ---
    std::unique_ptr<gpu::DeviceBuffer<CurrentPoint>> heater_voltage_points;
    std::unique_ptr<gpu::DeviceBuffer<CurrentPoint>> current_points, voltage_points;
    std::unique_ptr<gpu::DeviceBuffer<int>> circuit_mask;
    std::unique_ptr<gpu::DeviceBuffer<CircuitBranch>> circuit_branches;
    std::unique_ptr<gpu::DeviceBuffer<double>> circuit_r, circuit_emf, circuit_matrix, circuit_rhs,
        circuit_i, circuit_v;
    std::unique_ptr<gpu::DeviceBuffer<CurrentPoint>> circuit_voltage;
    bool has_compliant_drive = false;
    bool has_rc_drive = false;

    ElectricalDomain(const Scenario& s, const ThermalMesh& m)
        : mesh(build_electrical_mesh(s, m)),
          objects(mesh.objects.size()),
          edge_offsets(mesh.edge_offsets.size()),
          offsets(mesh.offsets.size()),
          adjacency(mesh.adjacency.size()),
          edges(mesh.edges.size()),
          g(mesh.edges.size()),
          sigma(objects.n ? m.volumes.size() : 0),
          diagonal(sigma.n),
          r(sigma.n),
          z(sigma.n),
          p(sigma.n),
          ap(sigma.n),
          potential_a(sigma.n),
          potential_b(sigma.n),
          power(sigma.n),
          state_a(s.cells.size()),
          state_b(s.cells.size()) {}

    void commit() noexcept {
        potential_a.swap_device_pointer(potential_b);
        state_a.swap_device_pointer(state_b);
    }
};
