#pragma once
// Modular electro-thermal constitutive headers:
//   - drive_profile.hpp      : piecewise-linear drive sampling, exact integrals & compliance
//   - impedance_response.hpp : R(T), charging Bc polarization & mixture conductivity
//   - rc_relaxation.hpp      : 1-RC Thevenin diffusion/concentration relaxation
//   - peltier_entropy.hpp    : reversible entropic Peltier heat (I * T * dU_oc/dT) & thermal EMF
//   - charge_aging.hpp       : positive-charge throughput R1 aging hazard
#include "battery_native/electrical/drive_profile.hpp"
#include "battery_native/electrical/impedance_response.hpp"
#include "battery_native/electrical/rc_relaxation.hpp"
#include "battery_native/electrical/peltier_entropy.hpp"
#include "battery_native/electrical/charge_aging.hpp"
