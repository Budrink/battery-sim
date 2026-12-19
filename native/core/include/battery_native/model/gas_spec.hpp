#pragma once

// Layer 1 (Contract & Domain Specs): Gas continuum model, transport solver
// options, compartments, orifices/channels, and gas-solid thermal contacts.

#include "battery_native/model/mechanics_spec.hpp"
#include "battery_native/model/thermal_spec.hpp"
#include "battery_native/model/types.hpp"

#include <cstdint>
#include <string>

namespace battery {

// Combines physical gas properties, transport mode switches, and numerical
// coupling budgets. Sections below explicitly separate physics from numerics
// while preserving POD layout for CUDA kernel argument copies.
struct GasModel {
    static constexpr int maximum_pressure_iterations = 8192;

    // --- Transport algorithm & coupling mode switches (numerical selection) ---
    bool split_transport = false; // thermal/chemistry stage, then pressure-driven mass stage
    bool cpu_local_transport = false;
    bool cuda_kawasaki_transport = false;
    bool cuda_batched_transport = false;       // shares the CUDA mixture adapter, not edge coloring
    bool cuda_deterministic_transport = false; // bounded, fixed-count conservative graph sweeps
    bool cuda_network_transport = false;       // simultaneous whole-graph deterministic analytic edge flux
    bool averaged_network_transport = false;   // coarse joint pressure + implicit throughflow payloads
    bool colored_kawasaki_transport = false;   // runtime alternative on the SAME network and inventories
    bool reactive_transit = false; // opt-in: integrate R3 while advecting, not only at resident endpoints

    // --- Physical closures & momentum / wall diagnostics ---
    // Optional lumped channel momentum. No fitted memory strength or lifetime.
    bool directional_inertia = false;
    bool kinetic_angular_connectivity = false; // diagnostic Gaussian closure, replaces turn-loss closure
    // Negative disables impacts. [0,1] is an explicit DIAGNOSTIC assumption,
    // not a calibrated shell property. Zero means elastic reflection.
    double diagnostic_wall_loss_mean = -1.;
    // Mechanical pressure load average. Seconds, not MC trials. Provisional
    // diagnostic default, not a calibrated material strength; zero disables.
    double shell_pressure_average_s = 1.;
    double dynamic_viscosity_pa_s = 0.; // required material property when inertia is enabled

    // --- Mixing & gas-solid coupling options ---
    bool implicit_network_mixing = false;  // joint finite-volume counterexchange, no pairwise mass cap
    bool joint_gas_surface_mixing = false; // simultaneous mixing and finite surface heat uptake
    bool free_gas_response_only =
        false; // free-gas convection must not change internal porous-cell conductivity
    int averaged_pressure_iterations = 512, averaged_payload_iterations = 16;
    bool pressure_pattern_predictor =
        false;                      // verified recycled pressure correction, not a physical extrapolation
    bool coupled_gas_films = false; // local exponential R3 + finite surface cooling
    double coupled_transport_interval_s = .01; // numerical coupling window, never a fitted material time
    double minimum_step_s = 0.;                // internal copy of simulation.minimum_dt_s, not a material law
    int deterministic_sweeps_per_step = 4;
    double deterministic_pressure_fraction = .75;
    double network_pressure_fraction = 1.; // limiter on simultaneous network pressure change

    // --- Physical mixing & volatile fuel properties ---
    // Equal-mass counterexchange through OPEN channels, independent of dP.
    double mixing_diffusivity_m2_s = 0., mixing_flow_fraction = 0.;
    // Optional unresolved thermal stirring in free gas. Separate from pressure
    // flow and disabled for pores; one conservative counterexchange of species
    // and sensible energy, never a heat source.
    double thermal_stirring_coefficient = 0., mixing_length_cap_m = .05, thermal_stirring_length_m = .02;
    double vapor_fuel_heat_j_kg = 0.; // common volatile pseudo-species

    // --- Kawasaki / stochastic packet numerical controls ---
    double batch_pressure_fraction = .2, batch_mean_threshold = 32.;
    // Preferred random-parcel granularity, NOT a physical transport coefficient.
    // 1/512 qualifies the one-second analytical observation tests; 1/32 biased
    // the ensemble temperature. One matching visit still adapts its support to
    // the finite interval, so this is not a universal local error guarantee.
    double kawasaki_packet_fraction = 1. / 512., kawasaki_tail_atol_pa = 100.;
    // Numerical work budget; 1 executes one scheduled set of matching visits.
    // Extra sweeps repeat only gas transport, never chemistry or solid heat.
    int kawasaki_max_transport_sweeps = 1;
    // Statistical nonintersecting maps. Zero partitions keeps the legacy
    // complete-color sweep for numerical comparisons, NOT another gas law.
    int kawasaki_map_bank_partitions = 32;
    int kawasaki_map_draws = 26;
    // Explicit numerical opt-in. The symbolic bundle contains topology only;
    // all physical coefficients and states are recomputed for each window.
    int global_endpoint_max_stages = 0, global_endpoint_strata = 65536;
    double global_endpoint_accuracy_factor = 1.;
    double kawasaki_tail_rtol = .001;
    std::uint64_t kawasaki_seed = 20261015;

    // --- Implicit transport & thermodynamic material constants ---
    bool implicit_local_transport = false; // opt-in conservative backward Euler
    double implicit_temperature_tolerance_k = .02;
    double implicit_tracer_relative_tolerance = .001;
    double local_exchange_interval_s = 1e-5; // numerical splitting interval, NOT a fit parameter
    double reference_temperature_k = 298.15;
    double cv_j_per_kg_k = 1000., specific_r_j_per_kg_k = 287.;
    double max_fraction_per_step = .01, max_temperature_step_k = .5;
    // Numerical pressure-relaxation control, not material/calibration parameters.
    double pressure_relaxation_fraction = .2;
    double pressure_absolute_tolerance_pa = 1., pressure_relative_tolerance = 1e-5;
};

// Open far-field control surface; never a contact through a solid. Renewal
// describes unresolved hood entrainment, with explicit equal mass in/out.
struct GasAmbientBoundary {
    bool enabled = false;
    double pressure_pa = 101325., temperature_k = 298.15, oxidizer_mass_fraction = .232;
    double area_m2 = 0., discharge_coefficient = .7, renewal_flow_m3_s = 0.;
    // Optional one-way pressure-relief cracking threshold [Pa] (0 = always-open passive/forced orifice).
    double relief_pressure_pa = 0.;
    // Optional buoyancy-driven bidirectional exchange coefficient through an open aperture
    // (Epstein 1988, zero at thermal equilibrium T_in == T_amb and zero on closed relief valves).
    double buoyancy_exchange_coefficient = 0., buoyancy_length_m = 0.;
};

struct GasCompartment {
    std::string id;
    int owner_cell = -1; // battery contents, or -1 for a receiving cavity
    double volume_m3 = 1e-4, initial_mass_kg = 0., initial_temperature_k = 298.15;
    // Effective oxygen-limited oxidation; rate is normalized at reaction_reference_k.
    // Oxidizer is a constituent of total gas mass; reaction changes its label,
    // not total mass. A common pseudo-species R/cv is retained after reaction.
    double initial_chemical_j = 0., initial_oxidizer_mass_fraction = 0.;
    double reaction_rate_per_s = 0., oxidizer_heat_j_per_kg = 13.1e6;
    double reaction_reference_k = 600., reaction_activation_j_per_mol = 0.;
    double ignition_temperature_k = 0.;
    // Optional mobile phase sharing ONE numerical solid volume (local LTE).
    // Independent of owner_cell, which is the legacy lumped source association.
    int thermal_cell = -1, thermal_volume = 0;
    // Optional occupied-volume closure for the reacting inventory. Zero keeps
    // an explicitly fixed pore volume; densities are never inferred from cp.
    double reactant_density_kg_m3 = 0., residue_density_kg_m3 = 0.;
    GasAmbientBoundary ambient;
};

struct GasChannel {
    std::string id, port_id;
    int from = -1, to = -1; // -1 destination is an explicit outside sink
    int shell_object = -1;
    bool internal = false; // adjacent local pore volumes; no exterior face port
    // Fixed orifices only. Progressive rupture derives area from its panel;
    // zero means unspecified, a supplied value must equal that physical face.
    double area_m2 = 0., discharge_coefficient = .7;
    double opening_pressure_pa = 0., outside_pressure_pa = 101325.;
    double strength_reference_k = 298.15, strength_temperature_scale_k = 1e6;
    bool rupture = false; // latched opening, separate from chemical D
    ShellOpeningLaw opening;
    // Opt-in directional thermal connection through this aperture. Geometry
    // chooses the first solid surface; zero preserves historical scenarios.
    double surface_link_h_w_per_m2_k = 0.;
    // Local shell voxel, x-fastest; -1 retains a whole-panel channel.
    int shell_thermal_volume = -1;
    bool passage = false;                    // free-space connection; area=0 explicitly blocks it
    double mixing_length_m = .01;            // geometric transport distance, not grid count
    double hydraulic_resistance_factor = 1.; // distributed passage length / reference length
    double stencil_weight = 1.; // angular quadrature, NEVER obstacle open-area fraction
    int mixing_axis = 0;                     // principal direction for the instantaneous gas metric
    Vec3 flow_direction;                     // explicit signed A->B direction; zero means unspecified
    double inertial_length_m = 0.;           // physical dual-channel length, required for directional inertia
};

struct GasContact {
    std::string port_id;
    int compartment = -1;
    double h_w_per_m2_k = 0.; // reference scale only, NEVER a separate flux law
    int thermal_volume = -1;
    bool has_connectivity = false;
    ConnectivityLaw connectivity;
    SurfaceConnectivity gas_surface_connectivity;
    // A gas-facing contact can have its own reverse boundary response without
    // altering the solid's bulk law or its contacts with other solids.
    bool has_solid_surface_connectivity = false;
    SurfaceConnectivity solid_surface_connectivity;
    // Geometric overlap of this gas region with the selected solid face.
    // Scales heat conductance AND kinetic collision area, not a fitted law.
    double surface_fraction = 1.;
    // Explicit effective surface law; replaces directed connectivity when set.
    // q/A = h*(Tgas-Tsolid) + c4*(Tgas^4-Tsolid^4), temperatures in kelvin.
    // No ray tracing, view factor, gas opacity, or new adjacency is implied.
    bool has_heat_exchange = false;
    double quartic_heat_transfer_w_per_m2_k4 = 0.;
    // Optional optically active hot-gas / flame radiation emissivity [0..1] added to directed
    // convective gas-to-solid conductance (smoothly activates above ~700 K; ~0 for ambient air).
    double gas_radiation_emissivity = 0.;
};

} // namespace battery
