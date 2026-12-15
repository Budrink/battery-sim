#pragma once

// Layer 4 (Bench State — Casing & Fracture Mechanics Domain):
// Owns shell patch geometry, committed/candidate damage & pressure history,
// fine-grained fracture pixels, and disposable leading-fracture rollback scratch.

struct MechanicsDomain {
    // --- Committed & candidate shell state ---
    // First volumes.n entries are coarse thermal-associated histories. The
    // independent mechanical pixels follow them; no ThermalState is allocated
    // for that tail. Prefix rollback and checkpoint copying include both parts.
    std::unique_ptr<gpu::DeviceBuffer<DeviceShellPatch>> shell_patches;
    std::unique_ptr<gpu::DeviceBuffer<ShellDamageState>> shell_damage, shell_next, shell_rates;
    std::unique_ptr<gpu::DeviceBuffer<double>> shell_pressure_a, shell_pressure_b;
    std::vector<DeviceShellPatch> shell_geometry;
    // Immutable diagnostic baseline; avoids searching gas channels on each observation.
    std::vector<double> reference_shell_damage;
    std::unique_ptr<gpu::DeviceIncidence> shell_channels_rows;
    std::unique_ptr<gpu::DeviceBuffer<int>> fracture_group_offsets;

    // --- Independent fracture-pixel mesh & workspace ---
    FractureMesh fracture_mesh;
    std::unique_ptr<gpu::DeviceBuffer<FracturePixel>> fracture_pixels;
    std::unique_ptr<gpu::DeviceBuffer<FractureBinding>> fracture_bindings;
    std::unique_ptr<gpu::DeviceBuffer<int>> pixel_groups, pixel_order;
    std::unique_ptr<gpu::DeviceBuffer<double>> pixel_load, pixel_delta, pixel_budget;
    std::unique_ptr<gpu::DeviceBuffer<ShellDamageState>> pixel_candidate;
    std::unique_ptr<gpu::DeviceIncidence> pixels_by_pixel, pixels_by_channel, pixels_by_thermal,
        pixels_by_gas;

    // --- Disposable plate-front & prefix rollback workspace ---
    // Never part of committed/checkpoint state. Committed buffers are never
    // mutated by prepare/retry; pointer swaps are restored before commit.
    std::unique_ptr<gpu::DeviceBuffer<double>> plate_delta, fracture_budget_scale;
    std::unique_ptr<gpu::DeviceBuffer<int>> plate_order;
    std::unique_ptr<gpu::DeviceBuffer<ShellDamageState>> plate_clocks;
    std::unique_ptr<gpu::DeviceBuffer<ThermalState>> prefix_solid;
    std::unique_ptr<gpu::DeviceBuffer<GasState>> prefix_gas;
    std::unique_ptr<gpu::DeviceBuffer<GasChannelState>> prefix_channels;
    std::unique_ptr<gpu::DeviceBuffer<ShellDamageState>> prefix_shell;
    bool prefix_inputs_active = false;
    bool prefix_applied = false;
    std::unique_ptr<gpu::DeviceBuffer<GasState>> fracture_pressure_snapshot;
    std::unique_ptr<gpu::DeviceBuffer<int>> fracture_active;
    int fracture_substeps = 1;

    const double* mechanical_pressure(const GasModel& gm) const noexcept {
        return gm.shell_pressure_average_s > 0. ? shell_pressure_a->p : nullptr;
    }

    void commit() noexcept {
        shell_pressure_a->swap_device_pointer(*shell_pressure_b);
        if (shell_patches)
            shell_damage->swap_device_pointer(*shell_next);
    }
};
