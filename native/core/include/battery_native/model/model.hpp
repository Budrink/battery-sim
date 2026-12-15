#pragma once

// Umbrella header for Layer 1 (Contract & Domain Specs).
// Prefer including the narrow domain header you need directly:
//   - types.hpp           (Vec3, enums, ScalarTable)
//   - aging_spec.hpp      (BusbarOxidationLaw, DielectricAgingLaw)
//   - thermal_spec.hpp    (HeatCapacityLaw, SurfaceConnectivity, ConnectivityLaw)
//   - chemistry_spec.hpp  (ConversionLaw, VolatileLaw, ResidueOxidationLaw, ReactionKinetics)
//   - electrical_spec.hpp (ElectricalLaw, ElectricalCircuit)
//   - mechanics_spec.hpp  (ShellOpeningLaw, ShellConfig)
//   - gas_spec.hpp        (GasModel, GasCompartment, GasChannel, GasContact)
//   - solver_settings.hpp (SimulationSettings, PhysicsModules)
//   - scenario_spec.hpp   (CellConfig, PortConfig, InterfaceConfig, AmbientBoundary, Scenario)
//   - observations.hpp    (CellState, InterfaceState, EventRecord)

#include "battery_native/model/aging_spec.hpp"
#include "battery_native/model/chemistry_spec.hpp"
#include "battery_native/model/electrical_spec.hpp"
#include "battery_native/model/gas_spec.hpp"
#include "battery_native/model/mechanics_spec.hpp"
#include "battery_native/model/observations.hpp"
#include "battery_native/model/scenario_spec.hpp"
#include "battery_native/model/solver_settings.hpp"
#include "battery_native/model/thermal_spec.hpp"
#include "battery_native/model/types.hpp"
