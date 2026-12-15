# PyBaMM vs. Tungar — Engineering Capability Comparison

| Capability | PyBaMM | Tungar |
|---|---|---|
| **Primary Focus** | 1D single-cell electrochemistry (electrode design, Li⁺ diffusion) | 3D multi-cell pack thermal management, lifecycle & safety |
| **3D Thermal Runaway & Cascade Propagation** | Not supported | **Native 3D CUDA solver** (validated on UL FSRI 30-cell fire test, ARC & NREL calorimetry) |
| **Venting, Gas Flow, Rupture & Flame (R3)** | Not supported | **Full 3D gas network**, stochastic vent rupture & vent-gas combustion |
| **Multi-Cell 3D Pack Geometry** | Single cell only *(external 0D/1D circuits via `liionpack`)* | **Native 3D packs** (cells, gaps, aluminum/steel enclosures, thermal barriers, busbar faults) |
| **Immersion Cooling & Custom BMS `I(T)`** | Requires custom Python scripting | **Built-in** dielectric fluid loop, sensor placement & custom BMS derating tables (CSV) |
| **End-to-End Lifecycle → Runaway Workflow** | Separate scripts; no runaway escalation | **Unified workflow:** fast multi-thousand cycle screening → 1-click 3D runaway escalation |
| **Compute Performance** | CPU / Python (hours for multi-cycle P2D packs) | **C++20 + NVIDIA CUDA GPU** (thousands of pack cycles in <0.1 s; 3D runaway in minutes) |
| **Data Required to Start** | 30–50 microscopic internal parameters (often requires cell teardown) | **Standard cell datasheet** + optional HPPC / RPT cycler logs (no teardown needed) |
| **User Interface & Collaboration** | Python code only | **Interactive 3D Desktop & Cloud UI** (Pack Builder, Cell Designer, live plots & 3D replay) |
| **Interoperability** | Outputs cell-level electrochemical curves | **Complements PyBaMM:** imports PyBaMM cell curves (`OCV`, `R(T, SOC)`, aging splits) directly into 3D pack models |

---

## Summary

**PyBaMM** excels at 1D cell-level electrochemistry. **Tungar** takes over at the **pack, immersion cooling, BMS control, and 3D thermal-runaway safety level** — turning standard cell datasheets (or existing PyBaMM outputs) into full 3D pack qualification on GPU.
