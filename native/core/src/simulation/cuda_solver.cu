#include "battery_native/gas/transport/orifice.hpp"
#include "battery_native/simulation/cuda_solver.hpp"
#include "battery_native/geometry/control_volume_geometry.hpp"
#include "battery_native/chemistry/reaction_step_bounds.hpp"
#include "battery_native/numerics/time_step_policy.hpp"
#include "battery_native/numerics/device_value.hpp"
#include "battery_native/io/checkpoint_io.hpp"
#include "battery_native/simulation/simulation.hpp"
#include "battery_native/thermal/state_geometry.hpp"
#include "battery_native/thermal/kawasaki_heat.hpp"
#include "battery_native/gas/mixing/gas_thermal_contact.hpp"
#include "battery_native/mechanics/failure.hpp"
#include "battery_native/chemistry/reaction.hpp"
#include "battery_native/chemistry/conversion.hpp"
#include "battery_native/chemistry/volatile_phase.hpp"
#include "battery_native/electrical/joule.hpp"
#include "battery_native/electrical/circuit_solve.hpp"
#include "battery_native/electrical/circuit_validation.hpp"
#include "battery_native/gas/transport/gas_timestep.hpp"
#include "battery_native/mechanics/pressure_history.hpp"
#include "battery_native/mechanics/shell_opening.hpp"
#include "battery_native/mechanics/deterministic_aperture.hpp"
#include "battery_native/mechanics/plate_fracture.hpp"
#include "battery_native/mechanics/stochastic_plate.hpp"
#include "battery_native/mechanics/fracture_mesh.hpp"
#include "battery_native/mechanics/aperture_transfer.hpp"
#include "battery_native/gas/transport/mass_mesh.hpp"
#include "battery_native/gas/transport/local_gas_transport.hpp"
#include "battery_native/gas/transport/cuda_gas_transport.hpp"
#include "battery_native/chemistry/gas_combustion.hpp"
#include "battery_native/chemistry/mixture_equilibrium.hpp"
#include "battery_native/chemistry/mixture_volume.hpp"
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <cstring>

#include "../mechanics/stochastic_plate_parallel.cuh"

namespace battery {
namespace {
void check(cudaError_t result, const char* context) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string(context) + ": " + cudaGetErrorString(result));
}
template <class T> struct Buffer {
    T* p = nullptr;
    std::size_t n = 0;
    explicit Buffer(std::size_t count) : n(count) {
        if (n)
            check(cudaMalloc(&p, n * sizeof(T)), "CUDA allocation");
    }
    ~Buffer() {
        if (p)
            cudaFree(p);
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    void upload(const std::vector<T>& v) {
        if (n)
            check(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice), "CUDA upload");
    }
    void download(std::vector<T>& v) const {
        v.resize(n);
        if (n)
            check(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "CUDA download");
    }
};
struct DeviceRows {
    const int* offsets;
    const int* ids;
};
struct StepResult {
    double dt;
    unsigned invalid;
    int gas_error;
};
__global__ void collect_gas_status(const int* error, StepResult* result) {
    result->gas_error = *error;
}
struct ObservationLayout {
    std::size_t cells, edges, gas, channels;
    std::size_t edge_offset() const { return cells * sizeof(CellState); }
    std::size_t gas_offset() const { return edge_offset() + edges * sizeof(InterfaceState); }
    std::size_t channel_offset() const { return gas_offset() + gas * sizeof(double); }
    std::size_t bytes() const { return channel_offset() + channels * sizeof(ChannelObservation); }
};
__global__ void pack_step_observations(int cells, const CellState* c, CellState* out_c,
        int edges, const InterfaceState* e, InterfaceState* out_e,
        int gases, const GasState* g, double* out_g,
        int channels, const GasChannelState* ch, ChannelObservation* out_ch) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < cells) out_c[i] = c[i];
    if (i < edges) out_e[i] = e[i];
    if (i < gases) out_g[i] = g[i].temperature_k;
    if (i < channels) out_ch[i] = {ch[i].opened_s, ch[i].open};
}
// Scalar controls travel in kernel arguments, not synchronous host uploads.
__global__ void set_step_controls(double* dt, double* hard, DeviceScalar cap_input) {
    const double cap = cap_input;
    *dt = cap;
    if (hard) *hard = cap;
}
struct StepSelection {
    double duration;
    int floor_activated, fracture_active;
};
__global__ void select_step_controls(double* dt, const double* hard, double cap, double floor,
                                     const int* active, StepSelection* result) {
    const double requested = *dt;
    const double selected = floor > 0. ? bounded_time_step(requested, *hard, cap, floor) : requested;
    result->duration = isfinite(requested) && requested > 0. ? selected : -1.;
    result->floor_activated = selected > requested;
    result->fracture_active = active ? *active : 0;
    *dt = result->duration;
}
// Stable CSR incidence lists: gather touches neighbours only, in input order.
// No device-side searching, appending, sorting or floating-point atomics.
struct Incidence {
    Buffer<int> offsets;
    std::unique_ptr<Buffer<int>> ids;
    explicit Incidence(const std::vector<std::vector<int>>& rows) : offsets(rows.size() + 1) {
        std::vector<int> starts{0}, flat;
        for (const auto& row : rows) {
            flat.insert(flat.end(), row.begin(), row.end());
            starts.push_back(static_cast<int>(flat.size()));
        }
        offsets.upload(starts);
        ids = std::make_unique<Buffer<int>>(flat.size());
        ids->upload(flat);
    }
    DeviceRows view() const {
        return {offsets.p, ids->p};
    }
};
struct Material {
    double capacity, energy, duration, onset, rate, temperature_scale, aging_multiplier;
    bool isothermal;
    bool is_battery;
    HeatCapacityLaw capacity_law;
    RunawayPulse pulse;
    BulkBoundaryPhase boundary_phase;
    ReactionKinetics kinetics;
    ReactionStructure structure;
    EnergyOutletLaw outlet;
    ConversionLaw conversion;
    GasModel gas_model;
    ElectricalLaw electrical;
    CurrentView current;
    CurrentView voltage;
};
__global__ void update_heater_drive(Material* materials, CurrentPoint* points, int object,
                                     double current, double voltage) {
    points[object] = {0., voltage};
    auto& m = materials[object];
    m.electrical.current_a = current;
    m.current = {nullptr, 0};
    m.voltage = {points + object, 1};
}
__device__ double maximum_structure(const Material& m, int axis) {
    if (m.conversion.enabled)
        return fmax(1., m.conversion.residue_conductivity[axis]);
    return m.structure.enabled
               ? fmax(1., fmax(m.structure.active_factor[axis], m.structure.residue_factor[axis]))
               : 1.;
}
// Geometry and verbose law records are cold data; kernels stream only this
// compact connectivity record. Dynamic material laws are shared by index.
struct DeviceVolume {
    int object;
    double capacity_j_per_k;
};
#include "../electrical/electrical_kernels.cuh"
#include "../electrical/circuit_kernels.cuh"
// Close derived constitutive fields from authoritative energy/composition.
// Used after thermal evolution AND after discrete structural events.
__device__ void close_thermal_temperature(const Material& m, const DeviceVolume& v, ThermalState& s) {
    if (m.conversion.enabled) {
        const double tref = m.gas_model.reference_temperature_k;
        s.temperature_k = tref + (s.stored_energy_j - v.capacity_j_per_k * tref) /
                                     conversion_capacity(m.conversion, s, v.capacity_j_per_k,
                                                         v.capacity_j_per_k / m.capacity);
    } else {
        if (m.capacity_law.factor.count)
            s.temperature_k =
                thermal_temperature(m.capacity_law, v.capacity_j_per_k, s.stored_energy_j, s.damage);
    }
}
__device__ void close_thermal_state(const Material& m, const DeviceVolume& v, ThermalState& s, double speed) {
    close_thermal_temperature(m, v, s);
    if (m.conversion.enabled)
        refresh_conversion(m.conversion, s, v.capacity_j_per_k / m.capacity, speed);
    else if (m.pulse.profile == RunawayProfile::Kinetic)
        refresh_reaction(m.kinetics, m.structure, s, m.energy * v.capacity_j_per_k / m.capacity, speed);
}
#include "../thermal/solid_transport_kernels.cuh"
#include "../thermal/kawasaki_heat_kernels.cuh"
#include "../gas/transport/gas_kernels.cuh"
#include "../mechanics/pressure_history_kernels.cuh"
#include "../chemistry/mixture_kernels.cuh"
#include "../mechanics/shell_kernels.cuh"
#include "../mechanics/shell_feedback.cuh"
#include "../mechanics/aperture_kernels.cuh"
#include "../mechanics/shell_work_kernels.cuh"
#include "../mechanics/shell_event_kernels.cuh"
#include "../mechanics/leading_shell_kernels.cuh"
#include "../mechanics/plate_front_kernels.cuh"
#include "../mechanics/fracture_pixel_kernels.cuh"
#include "../chemistry/solid_reaction_kernels.cuh"
#include "../chemistry/shared_short_kernels.cuh"
#include "macro_reduction_kernels.cuh"
int blocks(std::size_t count) {
    return static_cast<int>((count + 127) / 128);
}
// A rejected candidate is never published. Only integer error flags are atomic;
// no floating-point inventory/energy reduction depends on scheduling.
__global__ void validate_candidate_kernel(int nn, const ThermalState* nodes, int ng, const GasState* gas,
                                          int ne, const InterfaceState* edges, const double* dt,
                                          StepResult* result) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned error = 0;
    if (i == 0)
        result->dt = *dt;
    if (i < nn) {
        const auto& s = nodes[i];
        if (!isfinite(s.liquid_kg) || s.liquid_kg < 0)
            error |= 1;
        if (!isfinite(s.temperature_k) || s.temperature_k <= 0 || !isfinite(s.stored_energy_j) ||
            !isfinite(s.damage) || s.damage < 0 || s.damage > 1 || !isfinite(s.reactant_kg) ||
            s.reactant_kg < 0 || !isfinite(s.activated_kg) || s.activated_kg < 0 || !isfinite(s.residue_kg) ||
            s.residue_kg < 0 || !isfinite(s.healthy_charged_kg) || s.healthy_charged_kg < 0 ||
            s.healthy_charged_kg > s.activated_kg + 1e-14 || !isfinite(s.degraded_mass_kg) ||
            s.degraded_mass_kg < 0 || !isfinite(s.joule_energy_j) || s.joule_energy_j < 0 ||
            !isfinite(s.reversible_energy_j) ||
            !isfinite(s.precursor_charge_energy_j) || s.precursor_charge_energy_j < 0 ||
            !isfinite(s.electrical_chemical_input_j) || s.electrical_chemical_input_j < 0)
            error |= 1;
    }
    if (i < ng) {
        const auto& g = gas[i];
        if (!isfinite(g.vapor_kg) || g.vapor_kg < 0 || g.vapor_kg > g.mass_kg + 1e-14 ||
            !isfinite(g.latent_j) || g.latent_j < 0)
            error |= 2;
        if (!isfinite(g.temperature_k) || g.temperature_k <= 0 || !isfinite(g.pressure_pa) ||
            g.pressure_pa < 0 || !isfinite(g.mass_kg) || g.mass_kg <= 0 || !isfinite(g.energy_j) ||
            !isfinite(g.chemical_j) || g.chemical_j < -1e-10 || !isfinite(g.oxidizer_kg) ||
            g.oxidizer_kg < -1e-14 || g.oxidizer_kg > g.mass_kg + 1e-14)
            error |= 2;
    }
    if (i < ne) {
        const auto& e = edges[i];
        if (!isfinite(e.conductance_w_per_k) || e.conductance_w_per_k < 0 || !isfinite(e.damage) ||
            !isfinite(e.l_m))
            error |= 4;
    }
    if (error)
        atomicOr(&result->invalid, error);
}
} // namespace

#include "device_batch_types.cuh"
#include "solver_storage.cuh"
#include "diagnostics/failure.cuh"
#include "../mechanics/fracture_pixel_step.cuh"
#include "../thermal/kawasaki_heat_step.cuh"
#include "cuda_step.cuh"
#include "../mechanics/leading_shell_step.cuh"
#include "mass_transfer_stages.cuh"
#include "mass_step.cuh"
#include "device_batch.cuh"
CudaSolver::CudaSolver(const Scenario& s, const ThermalMesh& m, int tile)
    : impl_(std::make_unique<Impl>(s, m, tile)) {
    if (s.settings.monte_carlo_only) {
        if (!s.gas_compartments.empty() && !colored_kawasaki())
            throw std::invalid_argument("Application runs require Kawasaki gas transport");
        set_thermal_monte_carlo(true);
    }
    reset();
}
CudaSolver::~CudaSolver() = default;
const std::string& CudaSolver::device_name() const {
    return impl_->device;
}
const ThermalState* CudaSolver::device_field() const {
    return impl_->state_a.p;
}
#include "lifecycle/initialization.cuh"
bool CudaSolver::can_switch_gas_transport() const {
    return impl_->cuda_gas && impl_->cuda_gas->can_switch_transport();
}
bool CudaSolver::thermal_monte_carlo() const {
    return impl_->thermal_mc;
}
void CudaSolver::set_thermal_monte_carlo(bool enabled, std::uint64_t seed) {
    if (!enabled && impl_->scenario.settings.monte_carlo_only)
        throw std::logic_error("Deterministic heat is not an application transport mode");
    impl_->batch.reset();
    auto& p = *impl_;
    if (p.prepared || p.prefix_inputs_active)
        throw std::logic_error("Switch heat transport only between committed steps");
    if (enabled)
        p.initialize_heat_colors();
    p.thermal_mc = enabled;
    p.heat_seed = seed;
}
bool CudaSolver::colored_kawasaki() const {
    return impl_->cuda_gas && impl_->cuda_gas->colored_kawasaki();
}
void CudaSolver::set_colored_kawasaki(bool enabled) {
    if (!enabled && impl_->scenario.settings.monte_carlo_only)
        throw std::logic_error("Deterministic gas is not an application transport mode");
    impl_->batch.reset();
    if (impl_->prepared)
        throw std::logic_error("Switch gas transport only between committed steps");
    if (!can_switch_gas_transport())
        throw std::logic_error("This scenario does not support live gas transport switching");
    impl_->cuda_gas->set_colored_kawasaki(enabled);
}
double CudaSolver::prepare_step(double time, double cap, double safety, const RuntimeParameters& runtime) {
    auto& p = *impl_;
    p.batch.reset();
    p.prepared = false;
    struct Timer {
        double& total;
        std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
        ~Timer() {
            total += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        }
    } timer{p.profiling.prepare_s};
    if (!std::isfinite(time) || !std::isfinite(cap) || cap <= 0 || !std::isfinite(safety) || safety <= 0 ||
        safety > 1)
        throw std::invalid_argument("Invalid CUDA substep controls");
    for (double x : {runtime.interface_conductance_scale, runtime.ambient_conductance_scale,
                     runtime.damage_rate_scale, runtime.runaway_power_scale})
        if (!std::isfinite(x) || x < 0)
            throw std::invalid_argument("Invalid CUDA runtime multiplier");
    const auto accept = [&](double accepted) {
        const double floor = p.scenario.settings.minimum_dt_s;
        if (floor > 0.) {
            if (cap >= floor * (1. - 1e-12) && accepted < floor * (1. - 1e-12))
                throw std::runtime_error("Adaptive step violated minimum_dt_s");
            if (accepted < floor * (1. - 1e-12))
                ++p.profiling.aligned_short_steps;
            else if (p.profiling.minimum_regular_step_s == 0. ||
                     accepted < p.profiling.minimum_regular_step_s)
                p.profiling.minimum_regular_step_s = accepted;
        }
        if (p.gas_a.n)
            shell_pressure_history_kernel<<<p.work_blocks(p.gas_a.n), p.work_threads>>>(
                p.gas_a.n, p.gas_b.p, p.shell_pressure_a->p, p.shell_pressure_b->p,
                accepted, p.scenario.gas_model.shell_pressure_average_s);
        check(cudaGetLastError(), "mechanical pressure history candidate");
        p.prepared = true;
        return accepted;
    };
    if (p.scenario.gas_model.split_transport)
        return accept(p.prepare_split_step(time, cap, safety, runtime));
    p.propose_gas_transport(time);
    p.select_solid_step(time, cap, safety, runtime);
    p.select_gas_step(time, safety, runtime);
    p.apply_step_floor(cap);
    p.propose_processes(time, runtime);
    p.gather_candidate(time, runtime);
    const double dt = p.close_and_validate_candidate(time, runtime);
    return accept(dt);
}
void CudaSolver::discard_step() {
    impl_->prepared = false;
}
void CudaSolver::set_resistive_heater_power(std::size_t object, double power) {
    auto& p = *impl_;
    if (p.prepared || object >= p.scenario.cells.size() || !std::isfinite(power) || power < 0.)
        throw std::invalid_argument("Invalid heater drive update");
    const auto& c = p.scenario.cells[object];
    const auto& e = c.electrical;
    if (c.is_battery || c.conversion.enabled || !e.enabled || e.voltage_limited_current ||
        e.charge_acceptance_fraction != 0. || e.temperature_log_slope_per_k != 0. ||
        e.temperature_log_response.count || e.charge_log_slope != 0. ||
        e.polarization_resistance_fraction != 0. || e.polarization_tau_s != 0. ||
        has_peltier_entropy_law(e) || has_soc_impedance_law(e) || e.resistance_ohm <= 0. ||
        e.min_resistance_ohm != e.resistance_ohm || e.max_resistance_ohm != e.resistance_ohm)
        throw std::invalid_argument("Controlled heater must be a fixed-R passive resistor");
    const double current = std::sqrt(power / e.resistance_ohm);
    update_heater_drive<<<1, 1>>>(p.materials.p, p.heater_voltage_points->p, int(object),
                                  current, current * e.resistance_ohm);
    check(cudaGetLastError(), "heater drive update");
}
#include "persistence/checkpoint.cuh"
#include "persistence/rebase.cuh"
SolverProfile CudaSolver::profile() const {
    auto result = impl_->profiling;
    if (impl_->cuda_gas)
        impl_->cuda_gas->statistics(result);
    return result;
}
std::vector<double> CudaSolver::last_gas_film_heat_j() const {
    if (impl_->prepared || !impl_->cuda_gas)
        throw std::runtime_error("Film trace requires committed coupled CUDA state");
    return impl_->cuda_gas->last_film_heat_j();
}
void CudaSolver::commit_step() {
    auto& p = *impl_;
    if (!p.prepared)
        throw std::logic_error("No prepared CUDA substep");
    p.prepared = false;
    std::swap(p.shell_pressure_a->p, p.shell_pressure_b->p);
    if (p.thermal_mc)
        ++p.heat_sequence;
    std::swap(p.state_a.p, p.state_b.p);
    std::swap(p.gas_a.p, p.gas_b.p);
    std::swap(p.edge_state.p, p.edge_next.p);
    std::swap(p.channel_state.p, p.channel_next.p);
    if (p.shell_patches)
        std::swap(p.shell_damage->p, p.shell_next->p);
    std::swap(p.electrical_potential_a.p, p.electrical_potential_b.p);
    std::swap(p.electrical_a.p, p.electrical_b.p);
    if (p.cuda_gas)
        p.cuda_gas->commit();
    p.aggregate();
}
double CudaSolver::step(double time, double cap, double safety, const RuntimeParameters& runtime) {
    const double dt = prepare_step(time, cap, safety, runtime);
    commit_step();
    return dt;
}
#include "diagnostics/observations.cuh"
#include "diagnostics/energy_ledger.cuh"
void CudaSolver::download_gas_states(std::vector<GasState>& gas,
                                     std::vector<GasChannelState>& channels) const {
    impl_->gas_a.download(gas);
    impl_->channel_state.download(channels);
}
} // namespace battery
