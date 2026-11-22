#include "battery_native/gas/transport/cuda_gas_transport.hpp"
#include "battery_native/io/checkpoint_io.hpp"
#include "battery_native/gas/transport/kawasaki_gas_math.hpp"
#include "battery_native/chemistry/conversion.hpp"
#include "battery_native/gas/boundary/gas_ambient.hpp"
#include "battery_native/gas/boundary/forced_throughflow.hpp"
#include <set>
#include "battery_native/gas/transport/kinetic_boundary.hpp"
#include "battery_native/gas/transport/statistical_map_bank.hpp"
#include "battery_native/thermal/constitutive.hpp"
#include "batched_gas.cuh"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <map>
#include <nlohmann/json.hpp>
#include "global_endpoint/adapter.cuh"

namespace battery {
namespace {
namespace kg = kawasaki;
void checked(cudaError_t error) {
    if (error != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(error));
}
template <class T> struct DeviceArray {
    T* p = nullptr;
    std::size_t n;
    explicit DeviceArray(std::size_t count) : n(count) {
        if (n)
            checked(cudaMalloc(&p, n * sizeof(T)));
    }
    ~DeviceArray() {
        if (p)
            cudaFree(p);
    }
    void upload(const std::vector<T>& v) {
        if (v.size() != n)
            throw std::logic_error("CUDA gas upload size");
        if (n)
            checked(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    }
};
struct Binding {
    int solid = -1;
    double capacity = 0, fraction = 0;
    ConversionLaw conversion;
};
__global__ void import_mixture(int count, const Binding* bindings, const GasState* gas,
                               const ThermalState* solid, kg::Node* nodes, GasModel model) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const auto& b = bindings[i];
    const auto& g = gas[i];
    double cs = 0;
    if (b.solid >= 0)
        cs = b.conversion.enabled ? conversion_capacity(b.conversion, solid[b.solid], b.capacity, b.fraction)
                                  : b.capacity;
    auto n = kg::Node{g.mass_kg,        (cs + model.cv_j_per_kg_k * g.mass_kg) * g.temperature_k,
                      g.free_volume_m3, cs,
                      g.chemical_j,     g.oxidizer_kg};
    n.vapor = g.vapor_kg;
    n.latent = g.latent_j;
    nodes[i] = n;
}
// A single cooperative block owns this small network. Barriers between matchings
// avoid hundreds of kernel launches for the common chamber hub. No floating
// atomics, no simultaneous writes to shared endpoints, no host state roundtrip.
__global__ void network_step(int colors, const int* offsets, const int* ids, const kg::Edge* topology,
                             kg::Node* nodes, kg::Clock* clocks, GasChannelState* channels,
                             kg::Settings settings, GasModel model, double duration, int* error,
                             int node_count, GasCombustionView combustion) {
    __shared__ int failed;
    __shared__ double limits[256];
    if (threadIdx.x == 0)
        failed = 0;
    __syncthreads();
    double elapsed = 0;
    while (elapsed < duration) {
        double limit = 1e300;
        if (combustion.enabled)
            for (int i = threadIdx.x; i < node_count; i += blockDim.x)
                limit = fmin(limit, combustion_step_limit(nodes[i], combustion.laws[i], settings,
                                                          model.max_fraction_per_step,
                                                          model.max_temperature_step_k));
        limits[threadIdx.x] = limit;
        __syncthreads();
        for (int width = blockDim.x / 2; width; width /= 2) {
            if (threadIdx.x < width)
                limits[threadIdx.x] = fmin(limits[threadIdx.x], limits[threadIdx.x + width]);
            __syncthreads();
        }
        const double h = fmin(duration - elapsed, fmin(model.local_exchange_interval_s, limits[0]));
        if (elapsed + h == elapsed) {
            if (threadIdx.x == 0)
                *error = 5;
            return;
        }
        if (combustion.enabled && combustion.laws)
            for (int i = threadIdx.x; i < node_count; i += blockDim.x)
                if (!burn_gas(nodes[i], combustion.laws[i], settings, h / 2, model.max_fraction_per_step,
                              model.max_temperature_step_k))
                    atomicMax(&failed, 19);
        __syncthreads();
        if (failed) {
            if (threadIdx.x == 0)
                *error = failed;
            return;
        }
        for (int pass = 0; pass < 2; ++pass)
            for (int step = 0; step < colors; ++step) {
                const int color = pass ? colors - 1 - step : step;
                for (int j = offsets[color] + threadIdx.x; j < offsets[color + 1]; j += blockDim.x) {
                    const int id = ids[j];
                    auto edge = topology[id];
                    auto& channel = channels[id];
                    edge.area = channel.open ? channel.effective_area_m2 : 0.;
                    const auto before = nodes[edge.a];
                    const int code = kg::evolve(nodes[edge.a], nodes[edge.b], edge, clocks[id], settings,
                                                h / 2, kg::mix(model.kawasaki_seed), id);
                    if (code)
                        atomicMax(&failed, code);
                    const auto& after = nodes[edge.a];
                    const double dm = before.mass - after.mass;
                    // Convert absolute mixture energy packets back to gas-reference convention.
                    channel.transferred_kg += dm;
                    channel.transferred_energy_j += before.energy - after.energy -
                                                    dm * model.cv_j_per_kg_k * model.reference_temperature_k;
                    channel.transferred_chemical_j += before.chemical - after.chemical;
                    channel.transferred_oxidizer_kg += before.oxidizer - after.oxidizer;
                    channel.mass_flow_kg_s += dm / duration;
                }
                __syncthreads();
                if (failed) {
                    if (threadIdx.x == 0)
                        *error = failed;
                    return;
                }
            }
        if (combustion.enabled && combustion.laws)
            for (int i = threadIdx.x; i < node_count; i += blockDim.x)
                if (!burn_gas(nodes[i], combustion.laws[i], settings, h / 2, model.max_fraction_per_step,
                              model.max_temperature_step_k))
                    atomicMax(&failed, 19);
        __syncthreads();
        if (failed) {
            if (threadIdx.x == 0)
                *error = failed;
            return;
        }
        elapsed += h;
    }
}
__global__ void clear_rates(int count, GasChannelState* channels) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        channels[i].mass_flow_kg_s = 0;
}
__global__ void export_mixture(int count, const Binding* bindings, const kg::Node* nodes,
                               const GasState* input, GasState* output, ThermalState* solid,
                               const __grid_constant__ GasModel model,
                               const __grid_constant__ kg::Settings settings,
                               const GasAmbientBoundary* ambient, DeviceScalar duration_input, int* error) {
    const double duration = duration_input;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const auto& b = bindings[i];
    auto n = nodes[i];
    gas_ambient::Transfer q;
    if (ambient && ambient[i].enabled) {
        if (!gas_ambient::apply(n, ambient[i], settings, model.reference_temperature_k, duration, q))
            atomicMax(error, 32);
    }
    // Do not keep the entire ledger alive across the nonlinear root solver:
    // that spills dozens of unrelated doubles to per-thread local memory.
    auto g = input[i];
    g.released_energy_j += n.reaction_released_j;
    g.consumed_oxidizer_kg += n.reaction_oxidizer_kg;
    g.ambient_mass_out_kg += q.mass;
    g.ambient_energy_out_j += q.energy;
    g.ambient_chemical_out_j += q.chemical;
    g.ambient_oxidizer_out_kg += q.oxidizer;
    g.ambient_gross_in_kg += q.gross_in;
    g.ambient_gross_out_kg += q.gross_out;
    g.ambient_entropy_j_k += q.entropy;
    const double t = n.energy / (n.solid_capacity + model.cv_j_per_kg_k * n.mass);
    g.mass_kg = n.mass;
    g.chemical_j = n.chemical;
    g.oxidizer_kg = n.oxidizer;
    g.vapor_kg = n.vapor;
    g.latent_j = n.latent;
    g.temperature_k = t;
    g.energy_j = n.mass * model.cv_j_per_kg_k * (t - model.reference_temperature_k);
    g.pressure_pa = n.mass * model.specific_r_j_per_kg_k * t / n.volume;
    if (b.solid >= 0) {
        auto& s = solid[b.solid];
        s.stored_energy_j += n.solid_capacity * (t - s.temperature_k);
        s.temperature_k = t;
        s.mobile_capacity_j_per_k = n.mass * model.cv_j_per_kg_k;
    }
    output[i] = g;
}
} // namespace
#include "../mixing/gas_film_adapter.cuh"
#include "kinetic_wall_adapter.cuh"
#include "region_adapter.cuh"
#include "forced_ventilation.cuh"
#include "adapter/storage.cuh"
CudaGasTransport::CudaGasTransport(const Scenario& s, const ThermalMesh& m, const MassMesh& b)
    : impl_(std::make_unique<Impl>(s, m, b)) {
    reset();
}
CudaGasTransport::~CudaGasTransport() = default;
void CudaGasTransport::reset() {
    auto& p = *impl_;
    p.map_committed.upload({0});p.map_candidate.upload({0});
    if(p.regions)p.regions->reset();
    p.committed.upload(std::vector<kg::Clock>(p.committed.n));
    p.candidate.upload(std::vector<kg::Clock>(p.candidate.n));
    if (p.memory_committed) {
        p.memory_committed->upload(std::vector<gas_direction::Memory>(p.edges.n));
        p.memory_candidate->upload(std::vector<gas_direction::Memory>(p.edges.n));
    }
    p.batch_control.upload({batched_gas::Control{}});
    if (p.walls)
        p.walls->reset();
}
void CudaGasTransport::prepare(const GasState* input, GasState* output, ThermalState* solid,
                               GasChannelState* channels, DeviceScalar duration, bool continue_candidate,
                               bool defer_validation, bool combustion_enabled) {
    auto& p = *impl_;
    if (!(duration > 0 && std::isfinite(duration)))
        throw std::invalid_argument("Invalid CUDA gas duration");
    if(!continue_candidate && p.regions)p.regions->prepare();
    if(!continue_candidate)
        checked(cudaMemcpyAsync(p.map_candidate.p,p.map_committed.p,sizeof(std::uint64_t),cudaMemcpyDeviceToDevice));
    if (!continue_candidate && p.memory_committed && p.edges.n)
        checked(cudaMemcpyAsync(p.memory_candidate->p, p.memory_committed->p,
                                p.edges.n * sizeof(gas_direction::Memory), cudaMemcpyDeviceToDevice));
    if (!continue_candidate && p.committed.n)
        checked(cudaMemcpyAsync(p.candidate.p, p.committed.p, p.committed.n * sizeof(kg::Clock),
                                cudaMemcpyDeviceToDevice));
    if (!continue_candidate || !defer_validation)
        checked(cudaMemsetAsync(p.error.p, 0, sizeof(int)));
    if (p.nodes.n)
        import_mixture<<<(p.nodes.n + 127) / 128, 128>>>(p.nodes.n, p.bindings.p, input, solid, p.nodes.p,
                                                         p.model);
    if (p.walls) {
        if (!continue_candidate) p.walls->prepare();
        p.walls->advance(p.nodes.p, p.edges.p, p.directions->p, p.memory_candidate->p, channels, solid,
                         p.nodes.n, p.adjacency_offsets->p, p.adjacency->p,
                         DeviceScalar(double(duration)/2., duration.device, duration.scale/2.),
                         p.model.kawasaki_seed, p.error.p);
    }
    if (p.films)
        p.films->prepare(solid, p.nodes.p, p.settings);
    const bool active_combustion = p.has_combustion && combustion_enabled;
    const GasCombustionView chemistry =
        active_combustion || p.films
            ? GasCombustionView{p.combustion.p, active_combustion, p.films ? p.films->states.p : nullptr,
                                p.films ? p.films->view(solid) : GasFilmView{}}
            : GasCombustionView{};
    if (p.edges.n)
        clear_rates<<<(p.edges.n + 127) / 128, 128>>>(p.edges.n, channels);
    const bool skip_closed_maps = p.model.colored_kawasaki_transport && !p.memory_candidate && p.colors > 0 && !p.bank_count;
    if (skip_closed_maps)
        batched_gas::mark_open_maps<<<p.colors, 128>>>(p.colors, p.offsets->p, p.ids->p, p.edges.p,
                                                       channels, p.active_maps->p);
    if (p.global_endpoint) {
        batched_gas::ColoredWindow window{int(p.nodes.n),int(p.edges.n),p.colors,
            p.adjacency_offsets->p,p.adjacency->p,p.offsets->p,p.ids->p,p.edges.p,p.nodes.p,p.scratch->p,
            p.proposals->p,p.candidate.p,channels,p.settings,p.model,duration,p.error.p,p.batch_control.p,
            chemistry,p.mix_work->p,nullptr,nullptr,nullptr,p.map_order->p,nullptr,
            {p.bank_count,p.bank_slots,p.model.kawasaki_map_draws,p.bank_offsets?p.bank_offsets->p:nullptr,
             p.bank_ids?p.bank_ids->p:nullptr,p.map_candidate.p}};
        p.global_endpoint->advance(window);
    } else if (p.model.cuda_batched_transport)
        checked(batched_gas::launch(
            p.nodes.n, p.edges.n, p.adjacency_offsets->p, p.adjacency->p, p.edges.p, p.nodes.p, p.scratch->p,
            p.proposals->p, p.budgets->p, p.candidate.p, channels, p.settings, p.model, duration, p.error.p,
            p.batch_control.p, p.launch_threads, p.launch_blocks, chemistry, p.average_a ? p.average_a->p : nullptr,
            p.average_b ? p.average_b->p : nullptr, p.mix_work ? p.mix_work->p : nullptr,
            p.directions ? p.directions->p : nullptr, p.memory_candidate ? p.memory_candidate->p : nullptr,
            p.arrivals ? p.arrivals->p : nullptr, p.colors, p.offsets->p, p.ids->p, p.map_order->p,
            skip_closed_maps ? p.active_maps->p : nullptr, p.separate_window,
            {p.bank_count,p.bank_slots,p.model.kawasaki_map_draws,
             p.bank_offsets?p.bank_offsets->p:nullptr,p.bank_ids?p.bank_ids->p:nullptr,p.map_candidate.p}, p.regions?p.regions->view():batched_gas::RegionView{}));
    else
        network_step<<<1, 256>>>(p.colors, p.offsets->p, p.ids->p, p.edges.p, p.nodes.p, p.candidate.p,
                                 channels, p.settings, p.model, duration, p.error.p, p.nodes.n, chemistry);
    // Gather ordinary thermal exchange before the second impact half-stage;
    // it owns sensible heat, whereas impacts spend the existing edge K only.
    if (p.films)
        p.films->gather(solid);
    if (p.walls)
        p.walls->advance(p.nodes.p, p.edges.p, p.directions->p, p.memory_candidate->p, channels, solid,
                         p.nodes.n, p.adjacency_offsets->p, p.adjacency->p,
                         DeviceScalar(double(duration)/2., duration.device, duration.scale/2.),
                         p.model.kawasaki_seed, p.error.p);
    if (p.nodes.n)
        export_mixture<<<(p.nodes.n + 127) / 128, 128>>>(p.nodes.n, p.bindings.p, p.nodes.p, input, output,
                                                         solid, p.model, p.settings, p.ambient ? p.ambient->p : nullptr,
                                                         duration, p.error.p);
    if (p.forced) p.forced->advance(output, channels, p.model, duration);
    checked(cudaGetLastError());
    if (defer_validation) return;
    int error = 0;
    checked(cudaMemcpy(&error, p.error.p, sizeof(int), cudaMemcpyDeviceToHost));
    check_error(error, channels, duration);
}
const int* CudaGasTransport::device_error() const { return impl_->error.p; }
#include "adapter/failure.cuh"
void CudaGasTransport::commit() {
    if(impl_->regions)impl_->regions->commit();
    std::swap(impl_->committed.p, impl_->candidate.p);
    std::swap(impl_->map_committed.p,impl_->map_candidate.p);
    if (impl_->memory_committed)
        std::swap(impl_->memory_committed->p, impl_->memory_candidate->p);
    if (impl_->walls)
        std::swap(impl_->walls->committed.p, impl_->walls->candidate.p);
}
void CudaGasTransport::commit_device() {
    auto& p = *impl_;
    if(p.regions)p.regions->commit();
    checked(cudaMemcpyAsync(p.map_committed.p,p.map_candidate.p,sizeof(std::uint64_t),cudaMemcpyDeviceToDevice));
    if (p.committed.n)
        checked(cudaMemcpyAsync(p.committed.p, p.candidate.p, p.committed.n*sizeof(kg::Clock), cudaMemcpyDeviceToDevice));
    if (p.memory_committed && p.edges.n)
        checked(cudaMemcpyAsync(p.memory_committed->p, p.memory_candidate->p,
                                p.edges.n*sizeof(gas_direction::Memory), cudaMemcpyDeviceToDevice));
    if (p.walls && p.walls->committed.n)
        checked(cudaMemcpyAsync(p.walls->committed.p, p.walls->candidate.p,
                                p.walls->committed.n*sizeof(WallHistory), cudaMemcpyDeviceToDevice));
}
bool CudaGasTransport::can_switch_transport() const {
    return impl_->model.cuda_network_transport && impl_->model.averaged_network_transport;
}
bool CudaGasTransport::colored_kawasaki() const {
    return impl_->model.colored_kawasaki_transport;
}
void CudaGasTransport::set_colored_kawasaki(bool enabled) {
    if (!enabled && impl_->regions)
        throw std::runtime_error("Regional gas requires a fresh MC trajectory");
    if (!enabled && impl_->global_endpoint)
        throw std::runtime_error("Global endpoint is a Monte Carlo operator; start a fresh run to switch methods");
    if (!enabled && impl_->mc_only)
        throw std::logic_error("Deterministic gas is unavailable in application runs");
    if (!can_switch_transport())
        throw std::logic_error("Runtime Kawasaki switching requires the averaged CUDA adapter");
    impl_->model.colored_kawasaki_transport = enabled;
}
std::vector<gas_direction::Memory> CudaGasTransport::directional_memory() const {
    const auto& p = *impl_;
    if (!p.memory_committed)
        return {};
    std::vector<gas_direction::Memory> memory(p.edges.n);
    if (!memory.empty())
        checked(cudaMemcpy(memory.data(), p.memory_committed->p, memory.size() * sizeof(memory[0]),
                           cudaMemcpyDeviceToHost));
    return memory;
}
std::vector<double> CudaGasTransport::last_film_heat_j() const {
    const auto& p = *impl_;
    if (!p.films)
        throw std::runtime_error("Coupled gas film trace requires film adapter");
    std::vector<double> heat(p.films->heat.n);
    if (!heat.empty())
        checked(
            cudaMemcpy(heat.data(), p.films->heat.p, heat.size() * sizeof(double), cudaMemcpyDeviceToHost));
    return heat;
}
GasWallDiagnostics CudaGasTransport::wall_diagnostics() const {
    GasWallDiagnostics d;
    if (impl_->walls)
        for (const auto& h : impl_->walls->state()) {
            d.heat_j += h.cumulative.heat_j;
            d.events += h.clock.events;
            d.impulse_kg_m_s.x += h.cumulative.impulse.x;
            d.impulse_kg_m_s.y += h.cumulative.impulse.y;
            d.impulse_kg_m_s.z += h.cumulative.impulse.z;
        }
    return d;
}
#include "adapter/checkpoint.cuh"
#include "adapter/statistics.cuh"
} // namespace battery
