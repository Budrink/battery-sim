#include "battery_native/gas/mixing/gas_thermal_contact.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace battery;
void require(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }
int main() { try {
    GasThermalPatch p{}; p.has_heat_exchange = true;
    p.surface_area_m2 = .004; p.linear_heat_transfer_w_per_m2_k = .5;
    p.quartic_heat_transfer_w_per_m2_k4 = 2e-10;
    // Deliberately non-neutral legacy law: the explicit constitutive law replaces it.
    p.law = reference_gas_connectivity(100.);
    double worst = 0.; int count = 0;
    for (double a : {250., 298.15, 500., 1000., 2000., 4000.})
        for (double b : {250., 298.15, 500., 1000., 2000., 4000.})
            for (double damage : {0., .5, 1.}) {
                const double g = gas_contact_conductance(p, a, b, damage);
                const long double x = a, y = b;
                const long double q = .004L * (.5L*(x-y) + 2e-10L*(x*x*x*x-y*y*y*y));
                worst = std::max(worst, double(std::abs(g*(a-b)-q)/(1.+std::abs(q))));
                require(g >= 0., "Nonpassive conductance");
                require(g == gas_contact_conductance(p, b, a, damage, 1), "Nonreciprocal effective law");
                auto half=p; half.surface_area_m2 *= .5;
                require(gas_contact_conductance(half,a,b,damage)==g*.5,"Area counted incorrectly");
                ++count;
            }
    require(worst < 2e-14, "Quartic flux differs from independent fourth-power oracle");
    p.quartic_heat_transfer_w_per_m2_k4=0.;
    require(gas_contact_conductance(p, 4000., 250., 1.) == .002, "Linear-only limit");
    p.linear_heat_transfer_w_per_m2_k=0.;p.quartic_heat_transfer_w_per_m2_k4=2e-10;
    require(std::abs(gas_contact_conductance(p,300.,300.,0.)-.004*4*2e-10*300*300*300)<1e-18,
            "Equal-temperature tangent");
    p.has_heat_exchange=false;
    require(gas_contact_conductance(p,300.,300.,0.)==100.,"Legacy default changed");
    std::cout << "CPU linear/quartic cases="<<count<<" max relative flux error="<<worst<<'\n';
} catch(const std::exception& e) { std::cerr<<e.what()<<'\n';return 1; } }
