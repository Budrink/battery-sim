#pragma once

// Layer 4 (Step Execution Control & Diagnostics Workspace):
// Owns adaptive timestep controls, candidate validation status, CUDA Graph
// batch handle, packed observation readback buffers, and solver profiling.

struct StepControl {
    gpu::DeviceBuffer<double> dt{1}, cfl{1}, hard_dt{1};
    gpu::DeviceBuffer<StepResult> result{1};
    gpu::DeviceBuffer<StepSelection> selection{1};
    StepSelection selected{};

    double cached_interface_scale = -1.;
    double cached_ambient_scale = -1.;
    double cached_safety = -1.;
    bool prepared = false;
    int work_threads = 128;

    std::unique_ptr<DeviceBatchExecution> batch;
    bool capturing_batch = false;
    std::unique_ptr<gpu::DeviceBuffer<unsigned char>> step_observations;
    std::vector<unsigned char> host_observations;
    SolverProfile profiling;

    explicit StepControl(int tile) : work_threads(tile) {}

    int work_blocks(std::size_t n) const noexcept {
        return static_cast<int>((n + work_threads - 1) / work_threads);
    }

    DeviceScalar device_time(double time) const noexcept {
        return {time, capturing_batch ? &batch->clock.p->evaluation_time : nullptr};
    }

    DeviceScalar device_cap(double cap) const noexcept {
        return {cap, capturing_batch ? &batch->clock.p->cap : nullptr};
    }
};
