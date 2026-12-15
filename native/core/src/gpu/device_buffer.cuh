#pragma once

// Layer 4 (GPU Primitives): Canonical RAII device buffer, CSR incidence table,
// and error checking shared across all CUDA solver and transport units.
// Zero virtual dispatch; raw pointers pass directly into CUDA kernels.

#include <cuda_runtime.h>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace battery::gpu {

inline void check(cudaError_t result, const char* context) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string(context) + ": " + cudaGetErrorString(result));
}

inline void check(cudaError_t result) {
    if (result != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(result));
}

// Contiguous device-resident array with strict RAII ownership.
template <class T> struct DeviceBuffer {
    T* p = nullptr;
    std::size_t n = 0;

    DeviceBuffer() = default;
    explicit DeviceBuffer(std::size_t count) : n(count) {
        if (n)
            check(cudaMalloc(&p, n * sizeof(T)), "CUDA allocation");
    }
    ~DeviceBuffer() {
        if (p)
            cudaFree(p);
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& other) noexcept : p(std::exchange(other.p, nullptr)), n(std::exchange(other.n, 0)) {}
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            if (p)
                cudaFree(p);
            p = std::exchange(other.p, nullptr);
            n = std::exchange(other.n, 0);
        }
        return *this;
    }

    void upload(const std::vector<T>& values) {
        if (values.size() != n)
            throw std::logic_error("CUDA upload size mismatch");
        if (n)
            check(cudaMemcpy(p, values.data(), n * sizeof(T), cudaMemcpyHostToDevice), "CUDA upload");
    }

    void download(std::vector<T>& values) const {
        values.resize(n);
        if (n)
            check(cudaMemcpy(values.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "CUDA download");
    }

    void swap_device_pointer(DeviceBuffer<T>& other) noexcept {
        std::swap(p, other.p);
    }
};

// Non-owning CSR adjacency view passed by value into CUDA kernels.
struct DeviceRows {
    const int* offsets = nullptr;
    const int* ids = nullptr;
};

// Device-resident CSR incidence list built from host adjacency rows.
struct DeviceIncidence {
    DeviceBuffer<int> offsets;
    DeviceBuffer<int> ids;

    explicit DeviceIncidence(const std::vector<std::vector<int>>& rows)
        : offsets(rows.size() + 1), ids(total_entries(rows)) {
        std::vector<int> host_offsets{0};
        std::vector<int> host_ids;
        host_offsets.reserve(rows.size() + 1);
        host_ids.reserve(ids.n);
        for (const auto& row : rows) {
            host_ids.insert(host_ids.end(), row.begin(), row.end());
            host_offsets.push_back(static_cast<int>(host_ids.size()));
        }
        offsets.upload(host_offsets);
        ids.upload(host_ids);
    }

    DeviceRows view() const noexcept {
        return {offsets.p, ids.p};
    }

  private:
    static std::size_t total_entries(const std::vector<std::vector<int>>& rows) {
        std::size_t total = 0;
        for (const auto& row : rows)
            total += row.size();
        return total;
    }
};

} // namespace battery::gpu
