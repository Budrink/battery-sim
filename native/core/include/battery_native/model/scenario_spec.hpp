#pragma once

// Layer 1 (Contract & Domain Specs): Complete physical bench assembly contract
// (cells, ports, interfaces, ambient boundaries, failure triggers, and Scenario).

#include "battery_native/model/chemistry_spec.hpp"
#include "battery_native/model/electrical_spec.hpp"
#include "battery_native/model/gas_spec.hpp"
#include "battery_native/model/mechanics_spec.hpp"
#include "battery_native/model/solver_settings.hpp"
#include "battery_native/model/thermal_spec.hpp"
#include "battery_native/model/types.hpp"
#include "battery_native/simulation/heating_protocol.hpp"

#include <array>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace battery {
namespace geometry {
struct ControlVolumes;
}

struct PortConfig {
    std::string id;
    std::string cell_id;
    std::size_t cell_index = 0;
    std::string kind;
    std::string surface;
    double area_m2 = 0.0;
    Vec3 centroid_m;
    Vec3 normal;
    std::array<double, 2> rectangle_m{0., 0.}; // ordered axes (normal+1)%3, (normal+2)%3
};

struct CellConfig {
    std::string id;
    bool is_battery = true; // passive solids carry heat/damage but never initiate runaway
    std::string material_id = "unspecified";
    ShapeKind shape = ShapeKind::Prismatic;
    // Optional physical mesh supplied by a geometry generator. Algorithms
    // consume volumes/faces; display bounds are not physical volume measures.
    std::shared_ptr<const geometry::ControlVolumes> control_volumes;
    // Surface fracture pixels are geometry only: no thermal capacity, heat
    // graph endpoint or gas inventory is allocated for these volumes.
    std::shared_ptr<const geometry::ControlVolumes> fracture_volumes;
    std::vector<double> dimensions_m;
    Vec3 position_m;
    std::array<double, 4> orientation_xyzw{0.0, 0.0, 0.0, 1.0};
    double heat_capacity_j_per_k = 1.0;
    HeatCapacityLaw heat_capacity_law;
    double initial_temperature_k = 298.15;
    // Independent numerical resolution, NOT the connectivity threshold l0.
    std::array<int, 3> thermal_divisions{4, 4, 4};
    std::array<double, 3> conductivity_w_per_m_k{1.0, 1.0, 1.0};
    // Exact infinite INTERNAL conductivity limit; external contacts stay finite.
    bool isothermal = false;
    std::vector<double> initial_temperature_field_k;
    bool has_bulk_connectivity = false;
    ConnectivityLaw bulk_connectivity; // dimensionless factors are converted to face G by the mesher
    SurfaceConnectivity surface_connectivity;
    // Optional independent internal-edge response. Legacy bulk laws keep the
    // surface response unless this field is explicitly supplied.
    bool has_bulk_response = false;
    SurfaceConnectivity bulk_response;
    // Opt-in: use the same destroyed bulk factor in boundary half-volumes.
    bool bulk_destruction_on_boundary = false;
    BulkFailureTransient bulk_failure_transient;
    double aging_fraction = 0.0;
    double initial_damage = 0.0;
    double damage_onset_k = 420.0;
    double damage_rate_at_onset_per_s = 0.0;
    double damage_temperature_scale_k = 25.0;
    double aging_damage_multiplier = 0.0;
    double runaway_energy_j = 0.0;
    double runaway_duration_s = 1.0;
    RunawayPulse runaway_pulse;
    ReactionKinetics reaction_kinetics;
    ReactionStructure reaction_structure;
    EnergyOutletLaw energy_outlet;
    std::string energy_outlet_port;
    ConversionLaw conversion;
    ElectricalLaw electrical;
    std::vector<std::array<double, 2>> current_profile_a; // [physical seconds, amperes]
    std::vector<std::array<double, 2>> voltage_profile_v; // [physical seconds, terminal volts]
    std::string shell_contents_id;                        // physical casing panel, NOT a numerical region
};

struct InterfaceConfig {
    // Explicit apparatus reduction: one isothermal heater reservoir feeds the
    // target surface by area; its display slab is not an overlap constraint.
    bool lumped_heater = false;
    std::string id;
    std::string port_a;
    std::string port_b;
    std::size_t cell_a = 0;
    std::size_t cell_b = 0;
    Vec3 point_a_m;
    Vec3 point_b_m;
    std::string material_a;
    std::string material_b;
    std::string interface_material;
    ConnectivityLaw law;
    // Optional contact-material endpoint responses, instead of whole-object
    // profiles. Keeps an inner liner from changing bulk/gas/seam transport.
    bool has_endpoint_response = false;
    double initial_l_m = 0.0;
    double initial_damage = 0.0;
    EdgePhase initial_phase = EdgePhase::Low;
    // Ai*Fij=Aj*Fji, supplied by geometry, not a fitted heating power.
    bool radiative = false;
    double radiation_exchange_area_m2 = 0.;
    double effective_emissivity = 0.;
    double radiation_temperature_limit_k = 4000.;
};

struct AmbientBoundary {
    std::string id;
    std::string port_id;
    std::size_t cell_index = 0;
    double temperature_k = 298.15;
    double conductance_w_per_k = 0.0;
    // Optional measured forcing: piecewise-linear [time_s, temperature_k].
    // Must cover the complete scenario interval; no silent extrapolation.
    std::vector<std::array<double, 2>> temperature_profile;
    bool has_connectivity = false;
    ConnectivityLaw connectivity;
    SurfaceConnectivity remote_surface_connectivity;
    bool radiative = false;
    double effective_emissivity = 0.;
    double radiating_area_fraction = 1.;
    double radiation_temperature_limit_k = 4000.;
};

struct FailureEvent {
    std::size_t cell_index = 0;
    std::string cell_id;
    double time_s = 0.0;
    int thermal_volume = -1; // local x-fast index; -1 ignites the whole object
};

struct Scenario {
    std::string name;
    std::string source;
    std::string calibration_status;
    std::string geometry_status;
    SimulationSettings settings;
    std::vector<CellConfig> cells;
    std::vector<PortConfig> ports;
    std::vector<InterfaceConfig> interfaces;
    std::vector<AmbientBoundary> boundaries;
    std::vector<FailureEvent> primary_failures;
    std::vector<HeatingProtocol> heating_protocols;
    ElectricalCircuit electrical_circuit;
    GasModel gas_model;
    SurfaceConnectivity gas_surface_connectivity;
    ConnectivityLaw gas_mixing_connectivity;
    bool has_gas_mixing_connectivity = false;
    std::vector<GasCompartment> gas_compartments;
    std::vector<GasChannel> gas_channels;
    std::vector<GasContact> gas_contacts;
    std::vector<std::string> expected_runaway_order;
    bool has_expected_propagation = false;
    bool expected_propagation = false;
};

// Adds six non-overlapping physical panels, twelve seam contacts, and six
// contents contacts. Contents dimensions/capacity are EXCLUSIVE of the casing.
void add_physical_shell(Scenario&, const ShellConfig&);
// Refine passive surroundings only when present; battery zone counts are a model choice.
void refine_environment_mesh(Scenario& scenario, int scale);

} // namespace battery
