#pragma once
#include "battery_native/thermal/constitutive.hpp"
#include "battery_native/model/physics_modules.hpp"
#include <cmath>
#ifdef __CUDACC__
#define BN_IMP_HD __host__ __device__
#else
#define BN_IMP_HD
#endif

namespace battery {

// Additional charging polarization is a state of matter, not a clock driven
// by all positive current. Only accepted, unconsumed charging precursor counts;
// R1-derived precursor belongs to the reduced-conductivity mixture instead.
BN_IMP_HD inline double electrical_charge_polarization_fraction(double reactant, double healthy_charged) {
    const double healthy = reactant + healthy_charged;
    return healthy > 0. ? fmin(1., fmax(0., healthy_charged / healthy)) : 0.;
}

BN_IMP_HD inline bool has_soc_impedance_law(const ElectricalLaw& p) {
    return p.soc_log_response.count > 0;
}

BN_IMP_HD inline double electrical_resistance(const ElectricalLaw& p, double temperature,
                                              double polarization = 0., PhysicsModules modules = {},
                                              double coulomb_soc = .5) {
    const double thermal = !modules.temperature_impedance
                               ? 0.
                               : (p.temperature_log_response.count
                                      ? table_value(p.temperature_log_response, temperature)
                                      : p.temperature_log_slope_per_k *
                                            (temperature - p.reference_temperature_k));
    const double soc_term = (modules.soc_impedance && p.soc_log_response.count)
                                ? table_value(p.soc_log_response, fmin(1., fmax(0., coulomb_soc)))
                                : 0.;
    const double charge_term = modules.charge_aging ? p.charge_log_slope * polarization : 0.;
    const double exponent = thermal + soc_term + charge_term;
    return fmin(p.max_resistance_ohm,
                fmax(p.min_resistance_ohm, p.resistance_ohm * exp(fmin(80., fmax(-80., exponent)))));
}

// One effective coefficient for R1-derived B and ALL condensed products.
// A and healthy charged Bc retain intact conductivity; gas/void has none.
BN_IMP_HD inline double electrical_mixture_factor(const ElectricalLaw& e, const ConversionLaw& c,
                                                  double reactant, double activated, double residue,
                                                  double reference_mass, double healthy_charged = 0.,
                                                  PhysicsModules modules = {}) {
    if (!c.enabled || !modules.charge_aging)
        return 1.;
    return fmax(0., (reactant + healthy_charged +
                     e.product_conductivity_ratio * (activated - healthy_charged + residue)) /
                        reference_mass);
}

// Healthy material and condensed products conduct in parallel within one
// control volume. Only the healthy phase owns charging polarization. Applying
// its exp(b*Bc/(A+Bc)) to the products leaves an artificial charged-residue
// resistor after R2 has consumed almost all healthy matter.
BN_IMP_HD inline double electrical_mixture_conductivity(const ElectricalLaw& e, const ConversionLaw& c,
                                                        double temperature, double reactant, double activated,
                                                        double residue, double reference_mass,
                                                        double healthy_charged = 0.,
                                                        PhysicsModules modules = {},
                                                        double coulomb_soc = .5) {
    const double baseline = electrical_resistance(e, temperature, 0., modules, coulomb_soc);
    if (!c.enabled || !modules.charge_aging)
        return 1. / baseline;
    const double healthy = fmax(0., reactant + healthy_charged);
    const double products = fmax(0., activated - healthy_charged + residue);
    const double polarization = electrical_charge_polarization_fraction(reactant, healthy_charged);
    return (healthy / electrical_resistance(e, temperature, polarization, modules, coulomb_soc) +
            e.product_conductivity_ratio * products / baseline) /
           reference_mass;
}

// Charging formation and thermal degradation are distinct sources of the SAME
// precursor. Charging follows charge throughput, not R1's thermal Arrhenius.
// Charging acceptance is explicit; positive current is not itself damage.
BN_IMP_HD inline double charging_precursor_rate(const ConversionLaw& c, const ElectricalLaw& e,
                                                double charging_current, double capacity_fraction = 1.,
                                                PhysicsModules modules = {}) {
    if (!modules.charge_aging || !e.enabled || e.charge_acceptance_fraction <= 0. ||
        c.charge_conversion_per_nominal_charge <= 0.)
        return 0.;
    if (!(capacity_fraction > 1e-12))
        return 0.;
    return c.charge_conversion_per_nominal_charge * e.charge_acceptance_fraction *
           fmax(0., charging_current) / (e.nominal_capacity_coulomb * capacity_fraction);
}

} // namespace battery
#undef BN_IMP_HD
