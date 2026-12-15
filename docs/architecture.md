# Tungar Native C++/CUDA Core Architecture

This document defines the strict layered architecture of `native/` so any engineer can immediately locate contract parameters, physical laws, mesh topology, GPU bench state, and application adapters — while preserving **zero-overhead CUDA execution** and **checkpoint ABI stability**.

---

## 1. Five-Layer Dependency Hierarchy

Dependencies point strictly downward (`Layer N` may depend only on `Layer 1 .. N-1`). No circular dependencies and no upward includes.

```text
Layer 5: Application Adapters & Frontends
  native/run/           JSON contracts, datasheet builder, scenario editing, enclosure generators
  native/job/           Worker process CLI (job-v1), preflight limits, catalog export, artifacts
  native/visualization/ OpenGL/WebGL2 3D & 2D renderer, mesh primitives, thermal/gas field shaders
  native/ui/            Desktop ImGui workbench
  native/apps/          Thin executables (worker, viewer, wasm_viewer, headless)
         │
         ▼
Layer 4: Simulation Engine, GPU Primitives & Bench State
  native/core/include/battery_native/simulation/   Public Simulation & CudaSolver facade, State ABI
  native/core/src/gpu/                             Unified RAII GPU primitives (DeviceBuffer<T>, CudaCheck)
  native/core/src/simulation/                      Domain-grouped bench state, scratch/rollback, StepPipeline
         │
         ▼
Layer 3: Discretization & Topology Builders
  native/core/src/thermal/        ThermalMesh builder (solid cells, interfaces, gas patches, shells)
  native/core/src/gas/transport/  MassMesh & CUDA/CPU gas transport adapters
  native/core/src/electrical/     ElectricalMesh & circuit validation
  native/core/src/mechanics/      FractureMesh & aperture geometry
  native/core/src/geometry/       Control-volume geometry & cylindrical shells
         │
         ▼
Layer 2: Pure Physics Laws & Constitutive Closures
  native/core/include/battery_native/{chemistry,electrical,thermal,gas,mechanics,numerics}/
  Stateless, header-only `inline __host__ __device__` value-type formulas.
  Zero GPU allocations, zero JSON, zero I/O — unit-testable in complete isolation.
         │
         ▼
Layer 1: Contract Specifications & State ABI (former monolithic model.hpp)
  native/core/include/battery_native/model/
    types.hpp             Primitive value types (Vec3, ShapeKind, ScalarTable, enums)
    aging_spec.hpp        BusbarOxidationLaw, DielectricAgingLaw (external pack & fluid aging specs)
    chemistry_spec.hpp    ReactionKinetics, CyclicAgingLaw, ConversionLaw, VolatileLaw, ResidueOxidationLaw, RunawayPulse
    electrical_spec.hpp   ElectricalLaw (plus electrical/circuit_model.hpp)
    gas_spec.hpp          GasMaterialProperties, GasSolverOptions, GasModel, GasCompartment/Channel/Contact
    mechanics_spec.hpp    ShellConfig, ShellPlateProperties, Fracture/Opening specs
    scenario_spec.hpp     CellConfig, PortConfig, InterfaceConfig, AmbientBoundary, FailureEvent, Scenario
    solver_settings.hpp   SimulationSettings, PhysicsModules
    observations.hpp      CellState, InterfaceState, EventRecord (macro summaries)
    model.hpp             Umbrella header preserving backward compatibility for existing clients
  native/core/include/battery_native/simulation/state.hpp
    ThermalState, GasState, GasChannelState, ProcessDiagnostics (Checkpoint ABI — DO NOT reorder fields)
```

---

## 2. Where to Look ("5-Minute Onboarding Map")

| What you want to find | Where to look |
|---|---|
| Cell / module / boundary contract inputs | `native/core/include/battery_native/model/scenario_spec.hpp` and `native/run/src/contracts/schema/` |
| Interactive scenario editing commands | `native/run/src/contracts/editing/` |
| Enclosure geometry, openings & gas grid | `native/run/src/contracts/enclosure/` (`enclosure_medium.cpp`, `enclosure_openings.cpp`, `enclosure_gas_mesh.cpp`) |
| Decomposed cyclic aging & external aging laws | `native/core/include/battery_native/model/aging_spec.hpp`, `electrical/charge_aging.hpp`, `electrical/external_aging.hpp` |
| Unified 10k-cycle lifecycle & immersion solver | `native/run/include/battery_native/lifecycle/lifecycle_solver.hpp` & `native/run/src/lifecycle/lifecycle_solver.cpp` |
| Chemistry kinetics & thermal runaway parameters (`R1/R2/R3`) | `native/core/include/battery_native/model/chemistry_spec.hpp` & `native/core/include/battery_native/chemistry/` |
| Electrical (`R(T, SOC)`, 1-RC, Peltier, circuits) | `native/core/include/battery_native/model/electrical_spec.hpp` & `native/core/include/battery_native/electrical/` |
| Gas physical properties vs solver algorithm switches | `native/core/include/battery_native/model/gas_spec.hpp` |
| Shell rupture / fracture mechanics | `native/core/include/battery_native/model/mechanics_spec.hpp` & `native/core/include/battery_native/mechanics/` |
| Thermal mesh discretization & topology | `native/core/src/thermal/` (`mesh_geometry.cpp`, `mesh_solids.cpp`, `mesh_gas_validation.cpp`, `mesh_interfaces_boundaries.cpp`, `thermal_mesh.cpp`) |
| Committed bench state on GPU (`state_a`, `compartments_a`, `electrical.state_a`, `shell_damage`) | `native/core/src/simulation/domains/` (`solid_domain.cuh`, `electrical_domain.cuh`, `gas_domain.cuh`, `mechanics_domain.cuh`, `step_control.cuh`) |
| Substep execution order (`SelectDt → Propose → Gather → Validate → Commit`) | `native/core/src/simulation/cuda_step.cuh`, `mass_step.cuh`, `mass_transfer_stages.cuh` |
| CUDA memory allocation & error checking | `native/core/src/gpu/device_buffer.cuh` |
| Datasheet → physics parameter compiler | `native/run/src/contracts/datasheet/datasheet_builder.cpp` |
| Worker CLI (`--dump-catalog`, `--build-pack`, `--validate`, 3D & lifecycle runs) | `native/job/src/` (`preflight.cpp`, `catalog_export.cpp`, `scene_serializer.cpp`, `lifecycle_phase.cpp`, `runner.cpp`) |
| 3D geometry, shaders & ray picking (Desktop OpenGL + WebGL2 WASM) | `native/visualization/src/render/` (`shaders.cpp`, `mesh_primitives.cpp`, `camera_picking.cpp`, `renderer.cpp`) |

---

## 3. Non-Negotiable Performance & Correctness Rules

1. **Zero `virtual` calls in CUDA kernels or per-substep hot loops.** Physics laws stay `inline __host__ __device__` functions over POD/aggregate structs so NVCC inlines them into registers identically.
2. **Domain sub-structs = zero runtime overhead.** Grouping GPU buffers into `SolidDomain`, `ElectricalDomain`, `GasDomain`, `MechanicsDomain`, and `StepWorkspace` inside `CudaSolver::Impl` compiles to identical pointer offsets and kernel arguments — zero extra indirections or allocations.
3. **No `-rdc=true` across `.cu` units.** Keep hot CUDA kernels inside their optimized single-TU compilation boundary (preserving cross-function device inlining and respecting the workstation 4 GiB NVCC build RAM budget). Split host-side builders, lifecycle, serialization, and rendering into separate `.cpp` units.
4. **Checkpoint ABI immutability.** Field order and defaults in `ThermalState`, `GasState`, `GasChannelState` (`simulation/state.hpp`) are binary checkpoint ABI and must never be reordered without a versioned checkpoint migration.
5. **Measured verification gate.** Every refactoring phase must pass:
   - Resource-guarded build (`scripts/build_limited.sh`) with zero warnings in touched files,
   - Real CUDA unit/catalog tests via `scripts/performance/run_guarded.sh`,
   - Benchmark comparison against `data/development/refactor-baseline-20261213.json` (`median_step_ms`, `relative_energy_residual < 1e-9`).
