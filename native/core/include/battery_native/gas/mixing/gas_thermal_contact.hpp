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
    return evaluate_directed_geometry(patch.law, {}, patch.geometry_axis, gas_temperature, solid_temperature,
                                      0., solid_damage, 0., patch.geometry_weight, 0., 1., direction)
        .conductance_w_per_k;
}
} // namespace battery
