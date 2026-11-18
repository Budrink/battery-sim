#pragma once
#include "battery_native/simulation/state.hpp"
#include "battery_native/thermal/thermal_mesh.hpp"
#include "battery_native/gas/transport/gas_transport_stats.hpp"
#include "battery_native/electrical/electrical_mesh.hpp"
#include <cstdint>
#include <memory>
#include <string>

namespace battery {
struct RuntimeParameters;
struct ChannelObservation {
    double opened_s = 0.;
    bool open = false;
};
struct StepObservation {
    double time_s = 0., dt_s = 0.;
    std::vector<CellState> cells;
    std::vector<InterfaceState> interfaces;
    std::vector<double> gas_temperature_k;
    std::vector<ChannelObservation> channels;
    std::vector<HeatingProtocolState> heating;
};
struct BatchObservation {
    std::vector<StepObservation> steps;
    std::vector<HeatingProtocolState> heating;
    // A failed candidate never commits. Earlier completed steps remain usable.
    std::string error;
};
struct ShellDamageState;
// Conservative source-volume fractions; only explicit unvented graph rebasing.
struct GasRemap {
    std::size_t from, to;
    double fraction;
};
class CudaSolver {
  public:
    // Pointwise work may be tiled differently without changing summation order.
    // Reductions retain a fixed tree. Supported work tile sizes: 64,128,256.
    CudaSolver(const Scenario&, const ThermalMesh&, int pointwise_block_size = 128);
    ~CudaSolver();
    bool supports_device_batch() const;
    BatchObservation advance_device_batch(double time, double end, unsigned maximum_steps, double safety,
                                          const RuntimeParameters&, const std::vector<HeatingProtocolState>&);
    CudaSolver(const CudaSolver&) = delete;
    CudaSolver& operator=(const CudaSolver&) = delete;
    void reset();
    void ignite(std::size_t object, int local_volume, double time_s);
    double step(double time_s, double dt_cap, double stability, const RuntimeParameters&);
    // Transactional substep: prepare may be repeated/replaced without changing
    // the committed state. Only commit advances inventories/history. A second
    // commit is an error. reset/ignite discard any pending proposal.
    double prepare_step(double time_s, double dt_cap, double stability, const RuntimeParameters&);
    void commit_step();
    void discard_step();
    void set_colored_kawasaki(bool enabled);
    bool colored_kawasaki() const;
    bool can_switch_gas_transport() const;
    void set_thermal_monte_carlo(bool enabled, std::uint64_t seed = 20261110);
    bool thermal_monte_carlo() const;
    // Apparatus drive only: fixed-R passive resistor, explicit I2R and UI.
    // Does not inject a thermal source or alter any battery's chemistry/current.
    void set_resistive_heater_power(std::size_t object, double power_w);
    std::string save_state() const;
    void restore_state(const std::string&);
    void rebase_unvented_from(const CudaSolver&, const std::vector<GasRemap>&);
    std::vector<double> last_gas_film_heat_j() const;
    void download_macros(std::vector<CellState>&, std::vector<InterfaceState>&);
    void download_step_observations(std::vector<CellState>&, std::vector<InterfaceState>&,
                                    std::vector<double>& gas_temperature,
                                    std::vector<ChannelObservation>&);
    void download_field(std::vector<ThermalState>&) const;
    void download_shell_states(std::vector<ShellDamageState>&) const;
    void download_shell_pressure_history(std::vector<double>&) const;
    void download_link_states(std::vector<InterfaceState>&) const;
    // Last accepted beginning-of-step electrical constitutive snapshot.
    void download_electrical_states(std::vector<ElectricalState>&) const;
    const std::string& device_name() const;
    const ThermalState* device_field() const; // read-only, valid until the next step/reset
    ProcessDiagnostics process_diagnostics() const;
    SolverProfile profile() const;
    void download_gas_states(std::vector<GasState>&, std::vector<GasChannelState>&) const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace battery
