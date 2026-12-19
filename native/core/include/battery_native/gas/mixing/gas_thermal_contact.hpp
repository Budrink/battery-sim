#pragma once
#include "battery_native/thermal/thermal_mesh.hpp"
#include "battery_native/thermal/state_geometry.hpp"

namespace battery {
#ifdef __CUDACC__
__host__ __device__
#endif
inline double linear_quartic_surface_conductance(double area, double h, double c4,
                                                 double ta, double tb) {
    // Exact secant of the instantaneous flux, including equal temperatures.
    // No fourth-power subtraction, transcendental functions, or temperature cap.
    return area * (h + c4 * (ta + tb) * (ta * ta + tb * tb));
}
#ifdef __CUDACC__
__host__ __device__
#endif
inline double flame_gas_radiation_conductance(double area, double eps_flame, double gas_temperature,
                                              double solid_temperature) {
    // Optically thin combustion-gas / flame thermal radiation to adjacent surfaces.
    // Smoothly activates via logistic opening around 700 K (sooty CO2/H2O combustion gas)
    // so clean ambient air at 25-60 C has negligible radiative bias while flames at 1200-1800 K
    // deliver physical 50-100 kW/m2 radiative heat flux.
    if (!(eps_flame > 0. && area > 0.))
        return 0.;
    const double z = (gas_temperature - 700.0) / 100.0;
    const double open = z >= 0. ? 1.0 / (1.0 + exp(-z)) : exp(z) / (1.0 + exp(z));
    constexpr double sigma_sb = 5.670374419e-8;
    const double c4 = eps_flame * open * sigma_sb;
    return area * c4 * (gas_temperature + solid_temperature) *
           (gas_temperature * gas_temperature + solid_temperature * solid_temperature);
}
// Turn a supplied reference scale into the SAME directed contact law used by
// solids. No runtime scalar-film fallback exists. Reference state S=0 gives Gref.
inline ConnectivityLaw reference_gas_connectivity(double reference_g) {
    return reference_directed_connectivity(reference_g);
}
#ifdef __CUDACC__
__host__ __device__
#endif
    inline double
    gas_contact_conductance(const GasThermalPatch& patch, double gas_temperature, double solid_temperature,
                            double solid_damage, int direction = 0) {
    if (patch.has_heat_exchange)
        return linear_quartic_surface_conductance(
            patch.surface_area_m2, patch.linear_heat_transfer_w_per_m2_k,
            patch.quartic_heat_transfer_w_per_m2_k4, gas_temperature, solid_temperature);
    double g = evaluate_directed_geometry(patch.law, {}, patch.geometry_axis, gas_temperature,
                                          solid_temperature, 0., solid_damage, 0., patch.geometry_weight, 0.,
                                          1., direction)
                   .conductance_w_per_k;
    if (patch.gas_radiation_emissivity > 0.)
        g += flame_gas_radiation_conductance(patch.surface_area_m2, patch.gas_radiation_emissivity,
                                             gas_temperature, solid_temperature);
    return g;
}
} // namespace battery
