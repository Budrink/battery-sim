#pragma once

// Layer 4 (Bench State — Gas Continuum Domain):
// Owns gas compartment & channel state (committed/candidate/split-stage),
// CPU/CUDA transport backends, thermal-contact patches, and CSR incidence.

struct GasDomain {
    // --- Mesh & transport backends ---
    MassMesh mass_mesh;
    std::unique_ptr<LocalGasTransport> cpu_gas;
    std::unique_ptr<CudaGasTransport> cuda_gas;
    std::vector<GasState> host_gas;
    std::vector<ThermalState> host_solid;
    std::vector<GasChannelState> host_channels;

    // --- Committed state (a) & candidate/stage buffers (b) ---
    gpu::DeviceBuffer<GasState> compartments_a, compartments_b;
    std::unique_ptr<gpu::DeviceBuffer<GasState>> stage;
    gpu::DeviceBuffer<GasChannelState> channel_state, channel_next;

    // --- Topology, transfer scratch & incidence ---
    std::unique_ptr<gpu::DeviceBuffer<MassBinding>> mass_bindings;
    std::unique_ptr<gpu::DeviceBuffer<double>> mass_dt;
    gpu::DeviceBuffer<DeviceGas> config;
    gpu::DeviceBuffer<DeviceChannel> channels;
    gpu::DeviceBuffer<GasThermalPatch> patches;
    gpu::DeviceBuffer<double> flux, conductance, channel_mass_cap;
    gpu::DeviceBuffer<GasTransfer> channel_transfer, reaction;
    std::unique_ptr<gpu::DeviceBuffer<int>> aperture_patch_ids;
    std::unique_ptr<gpu::DeviceIncidence> aperture_channel_rows;
    std::unique_ptr<gpu::DeviceIncidence> volume_patches, patches_rows, channels_rows, sources_rows;

    GasDomain(const Scenario& s, const ThermalMesh& m)
        : mass_mesh(build_mass_mesh(s, m)),
          compartments_a(s.gas_compartments.size()),
          compartments_b(s.gas_compartments.size()),
          channel_state(s.gas_channels.size()),
          channel_next(s.gas_channels.size()),
          config(s.gas_compartments.size()),
          channels(s.gas_channels.size()),
          patches(m.gas_patches.size()),
          flux(m.gas_patches.size()),
          conductance(m.gas_patches.size()),
          channel_mass_cap(s.gas_channels.size()),
          channel_transfer(s.gas_channels.size()),
          reaction(s.gas_compartments.size()) {}

    void commit() {
        compartments_a.swap_device_pointer(compartments_b);
        channel_state.swap_device_pointer(channel_next);
        if (cuda_gas)
            cuda_gas->commit();
    }
};
