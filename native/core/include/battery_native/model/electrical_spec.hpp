#pragma once

// Layer 1 (Contract & Domain Specs): Electrical resistance, polarization (1-RC),
// Peltier/entropic heat, and pack circuit specifications.

#include "battery_native/electrical/circuit_model.hpp"
#include "battery_native/model/types.hpp"

namespace battery {

// Reference whole-cell OHMIC resistance, calibrated on the intact homogeneous
// geometry. Kirchhoff redistributes a prescribed total current on the core mesh.
struct ElectricalLaw {
    bool enabled = false;
    // False: recorded current is authoritative; inconsistent U/I is an error.
    // True: current is a nonnegative source setpoint with voltage compliance.
    bool voltage_limited_current = false;
    double current_a = 0., resistance_ohm = .01, reference_temperature_k = 298.15;
    double temperature_log_slope_per_k = 0.;
    ScalarTable temperature_log_response;   // log(R_T/R_ref); exclusive with nonzero scalar slope
    double product_conductivity_ratio = .2; // common R1/R2 condensed residue, not ash
    int terminal_axis = 2;                  // equipotential opposite full faces; explicit effective geometry
    double reversible_voltage_floor_v = 0.; // declared prior, not inferred OCV; only a charge-work bound
    double min_resistance_ohm = 1e-6, max_resistance_ohm = 1.;
    double max_temperature_step_k = .5;
    double charge_acceptance_fraction = 0., nominal_capacity_coulomb = 0.;
    // Charging polarization: R *= exp(slope * Bc/(A+Bc)), local committed
    // accepted precursor stock. R2 consumption removes this contribution.
    // Not total SOC, a throughput clock, a second mixture penalty, or U/I.
    double charge_log_slope = 0.;
    // Optional 1-RC Thevenin relaxation: total steady-state resistance_ohm splits
    // into instantaneous series R0 = (1 - alpha) * R and relaxing R1 = alpha * R
    // with time constant polarization_tau_s = R1 * C1. Zero disables RC relaxation.
    double polarization_resistance_fraction = 0., polarization_tau_s = 0.;
    // Optional reversible electrochemical Peltier / entropic law:
    // dQ_rev = d_q_signed * T * (dU_oc / dT)(SOC). Zero disables Peltier entropy.
    double entropic_v_per_k = 0.;
    ScalarTable entropic_soc_response; // [SOC in 0..1, dU_oc/dT in V/K]; exclusive with scalar entropic_v_per_k
    ScalarTable soc_log_response;      // [SOC in 0..1, log(R(SOC)/R_ref)]; optional low/high SOC impedance curve
    double initial_soc_fraction = .5;  // [0..1] initial Coulombic SOC when conversion law is absent
};

} // namespace battery
