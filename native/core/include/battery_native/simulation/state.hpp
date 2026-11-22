#pragma once
#include "battery_native/model/model.hpp"

// Backend-independent physical state and diagnostics. Field order is also the
// checkpoint ABI: moving definitions must not change layout or defaults.
namespace battery {
struct ThermalState {
    double temperature_k = 298.15;
    double stored_energy_j = 0; // authoritative when a node capacity law is enabled
    double damage = 0;
    double released_energy_j = 0;
    double joule_energy_j = 0; // supplied electrically, never charged to chemical reserve
    double boundary_energy_out_j = 0;
    double runaway_started_s = -1;
    double reaction_progress_s = 0; // reaction clock; runtime power scale pauses/speeds it
    double chemical_energy_remaining_j = 0;
    double ejected_chemical_energy_j = 0;
    double vent_heat_out_j = 0;
    double chemical_power_w = 0;               // current gross chemical rate, before discharge
    double conductivity_factor[3]{1., 1., 1.}; // cached local constitutive state
    CellMode mode = CellMode::Healthy;
    double reactant_kg = 0., activated_kg = 0., residue_kg = 0.;
    double healthy_charged_kg = 0.; // protected subset of activated_kg; R2 consumes only the remainder
    double degraded_mass_kg = 0.;   // cumulative R1 only; R2 conversion is separate
    double gross_reaction_energy_j = 0.;
    double sterilized_chemical_j = 0.; // (1-φ) q da: R1 inert path, not heat
    // B has healthy charged and R1-derived fractions, with one energy ledger.
    // A already owns intrinsic chemical energy q*A. Charging adds electrical
    // energy to B; ordinary degradation only transfers that intrinsic reserve.
    double precursor_charge_energy_j = 0.; // total paid reserve; q*healthy_charged_kg remains protected
    double electrical_chemical_input_j = 0.; // cumulative external work stored
    double precursor_from_charge_kg = 0., precursor_from_degradation_kg = 0.;
    // Per-substep source to the owner's gas compartment.
    double generated_gas_kg = 0., generated_gas_energy_j = 0., generated_gas_chemical_j = 0.;
    double mobile_capacity_j_per_k = 0.; // derived LTE cache; gas inventory owns its energy
    double liquid_kg = 0., evaporated_kg = 0., condensed_kg = 0.;
    double r2_generated_gas_kg = 0., r2_reacted_kg = 0.;
    // Replicated cell-level stochastic clock; trial state makes rollback automatic.
    double internal_short_hazard = 0.;
    double internal_short_threshold = 0.; // positive Exp(1) draw; H==threshold latches breakdown
    // Signed reversible entropic (Peltier) heat ledger (dQ_rev < 0 endothermic, > 0 exothermic).
    double reversible_energy_j = 0.;
};
struct GasState {
    double mass_kg = 0., energy_j = 0., chemical_j = 0.;
    double temperature_k = 298.15, pressure_pa = 0.;
    double oxidizer_kg = 0., consumed_oxidizer_kg = 0., released_energy_j = 0.;
    double free_volume_m3 = 0.;
    double vapor_kg = 0., latent_j = 0.; // condensable vapor + mobile phase-reference energy
    // Signed OUTWARD open-boundary ledgers (inflow can be negative). These
    // travel with the numerical volume, never with its mobile mixture.
    double ambient_mass_out_kg = 0., ambient_energy_out_j = 0.;
    double ambient_chemical_out_j = 0., ambient_oxidizer_out_kg = 0.;
    double ambient_gross_in_kg = 0., ambient_gross_out_kg = 0., ambient_entropy_j_k = 0.;
};
struct GasChannelState {
    bool open = false;
    // Signed in configured from -> to orientation; internal channels can reverse.
    double opened_s = -1., mass_flow_kg_s = 0.;
    double proposed_mass_flow_kg_s = 0.; // same substep, before equalization cap
    double transferred_kg = 0., transferred_energy_j = 0., transferred_chemical_j = 0.;
    double transferred_oxidizer_kg = 0.;
    double surface_energy_j = 0.; // signed heat diverted from arriving enthalpy
    double fracture_work_j = 0.;  // irreversible work, not a second heat source
    // End-state aperture; mass_flow is the accepted previous substep's rate.
    double opening_fraction = 0., effective_area_m2 = 0.;
    double max_bulk_damage = 0., max_seam_damage = 0.; // progressive law only
    double max_thermal_damage = 0.;                    // weakening, distinct from mechanical opening
    double aperture_radius_m = 0.;                     // circle/valve; derived on diagnostic download
    double mixed_mass_kg = 0.;                         // cumulative EACH-WAY mass, net mass remains zero
    double transferred_vapor_kg = 0., transferred_latent_j = 0.;
    std::array<double, 4> aperture_strips_m{}; // seam fronts: -u,+u,-v,+v
};
struct FracturePixelObservation {
    int object = -1, local = -1;
    double opening_fraction = 0.;
};
struct ProcessDiagnostics {
    std::vector<GasState> gas;
    std::vector<GasChannelState> channels;
    std::vector<FracturePixelObservation> fracture_pixels;
    double mass_residual_kg = 0., thermal_residual_j = 0., chemical_residual_j = 0.;
    double escaped_mass_kg = 0., escaped_energy_j = 0., escaped_chemical_j = 0.;
    double oxidizer_residual_kg = 0., escaped_oxidizer_kg = 0.;
    double fracture_work_j = 0.;
    double gas_kinetic_j = 0.; // separate reservoir, included in the total energy residual
    double joule_energy_j = 0.;
    double electrical_chemical_input_j = 0.;
    double reversible_energy_j = 0.;
};
} // namespace battery
