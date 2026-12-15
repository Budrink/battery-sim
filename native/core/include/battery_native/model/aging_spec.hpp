#pragma once

namespace battery {

// Layer 1 (Contract & Domain Specs): External pack-level & cooling-medium aging laws.
// Kept strictly as POD/value-type contracts with zero JSON or I/O dependencies.
// Note: Default coefficients are engineering priors (`calibrated = false`) until
// fitted to laboratory bolted-joint contact aging or dielectric fluid TAN/BDV tests.

struct BusbarOxidationLaw {
    bool enabled = true;
    bool calibrated = false;
    double reference_temperature_k = 303.15;
    double activation_energy_j_per_mol = 52000.0;
    double reference_cycle_duration_s = 7200.0;
    double rate_ohm_per_ref_cycle = 1.0e-8; // ~0.03 mOhm over 3000 nominal cycles at 30 C
    double current_acceleration_gain = 0.35;
    double reference_c_rate = 0.65;
    double max_resistance_ohm = 0.015;
};

struct DielectricAgingLaw {
    bool enabled = true;
    bool calibrated = false;
    double reference_temperature_k = 303.15;
    double activation_energy_j_per_mol = 65000.0; // IEC 60076 / Montsinger oil thermal-aging scale
    double reference_cycle_duration_s = 7200.0;
    double rate_per_ref_cycle = 8.3e-6; // ~2.5% aging over 3000 cycles at 30 C; ~10-12% at 48 C
    double viscosity_growth_gain = 0.85;
    double bdv_loss_gain = 0.55;
};

} // namespace battery
