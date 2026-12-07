# BatterySim — Technical Model Overview

## 1. What the Model Simulates

**BatterySim** is a native 3D physics-based CUDA solver for simulating the thermal, electrical, and thermal-runaway behavior of lithium-ion cells and battery modules. All simulations advance in physical time with strict conservation of energy, mass, chemical inventory, and oxygen.

The model covers three coupled domains:

1. **Thermal Runaway and Cascade Propagation (with 3D Gas Transport and Combustion)**
   - 3D heat conduction inside the cell core, through the metallic can/shell, thermal pads, solid contacts, and enclosure walls (cylindrical and prismatic/pouch geometries).
   - Chemical degradation of active material (`R1`) and exothermic thermal runaway (`R2`) releasing heat and combustible vent gas.
   - Liquid electrolyte evaporation and condensation (latent heat of vaporization, internal pressure buildup).
   - Mechanical and thermal rupture of the cell casing / safety vent driven by pressure differential and temperature (no artificial timed-ignition triggers).
   - 3D gas transport inside the enclosure cavity, venting through openings to ambient air, and gas/electrolyte-vapor combustion (`R3`) limited by local oxygen inventory.
   - Cell-to-cell thermal and hot-gas propagation (predicting whether and when a cascading runaway occurs).

2. **Electro-Thermal Behavior Under Normal and High-Load Operation**
   - **1-RC Thevenin** equivalent electrical circuit ($R_0 + R_1(\tau_1)$) with exact analytical accounting of polarization energy.
   - Irreversible Joule heating ($I^2 R$), reversible entropic Peltier heating ($I \cdot T \cdot \mathrm{d}U_{\text{oc}}/\mathrm{d}T$), and temperature/SOC-dependent impedance $R(T)$, $R(\text{SOC})$.
   - Coupled DC current redistribution across series/parallel networks (`solved_dc`) as individual cells heat up or degrade.

3. **Cyclic and Calendar Aging**
   - **Coupled aging inside the 3D solver**: Arrhenius calendar degradation (storage temperature) and charge-throughput cyclic degradation (affecting usable capacity, internal resistance growth, and thermal balance; sharing the same finite `R1` inventory when transitioning into thermal runaway).
   - **Protocol-level capacity-retention models (dedicated cycle-life mode)**: capacity fade (Ah) over hundreds to thousands of cycles for a given temperature and charge/discharge protocol.

---

## 2. Inputs

### 2.1. Inputs for 3D Simulation (Thermal Runaway, Cascade, Electro-Thermal, Coupled Aging)

An experiment is defined by a single JSON contract (or assembled interactively in the desktop Experiment Editor without hand-editing JSON):

1. **Geometry and Assembly Layout**
   - Cell form factor and dimensions: cylinder (18650 / 21700 / 26650, etc.), prismatic, or pouch; 3D position and orientation of each cell.
   - Enclosure (case): internal dimensions, thickness and material of all 6 walls, vent openings (circular/rectangular, wall face, coordinates, size).
   - Passive components: thermal pads, insulation barriers, external heaters, and solid-to-solid thermal contacts.
2. **Battery Model Parameters** (selectable from ready-made calibrated catalog presets — `Panasonic NCR18650B`, `LG INR18650HG2`, `Samsung INR21700-30T`, `Samsung INR21700-50E`, `Kokam SLPB533459H4`, `A123 ANR26650M1-B`, etc. — or custom-defined):
   - Thermal: total core heat capacity (J/K), anisotropic thermal conductivity $k_{x,y,z}$ (W/(m·K)), metallic shell properties (thickness, density, $c_p$, $k$, core-to-shell contact conductance).
   - Electrical: nominal capacity (Ah), $R_0$, polarization share and time constant ($R_1$, $\tau_1$), $R(T)$, $R(\text{SOC})$, and entropic $\mathrm{d}U_{\text{oc}}/\mathrm{d}T$ curves.
   - Chemical & venting (`R1 / R2` + electrolyte): reactive mass, specific reaction enthalpy, gas mass yield and gas-fuel energy share, Arrhenius kinetics ($k, T_{\text{ref}}, E_a$), liquid electrolyte mass and boiling parameters, safety vent / shell rupture parameters (opening pressure differential, fracture energy).
3. **Initial State and Boundary Conditions**
   - Per cell: initial temperature $T_0$, initial state of charge $\text{SOC}_0$, initial aging/damage fraction.
   - Enclosure atmosphere: initial gas temperature, oxygen mass fraction (e.g., `23.2%` for air or `0%` for inert nitrogen), initial gas mass/pressure, global `R3` combustion law (electrolyte vapor heating value and heat released per kg $O_2$).
   - External drivers: electrical circuit / current or voltage profiles, external heaters (power, ramp controller, cutoff temperature), external cooling boundaries (convective $h$, ambient temperature, radiation).
4. **Numerical Settings**
   - Simulation duration, per-cell thermal mesh resolution, enclosure gas mesh size, and telemetry output interval.

### 2.2. Inputs for Long-Term Aging (Cyclic and Calendar Capacity Fade)

For long-duration cycle-life studies (hundreds to thousands of cycles), inputs are structured separately from 3D runaway runs:
- **Cell type / calibrated aging profile** (e.g., `Samsung INR21700-30T`, `Kokam SLPB533459H4`, `Panasonic NCR18650B`, `LG INR18650HG2`).
- **Usage history**:
  - either a time series of measured/synthetic current $I(t)$ and temperature $T(t)$ (including storage pauses);
  - or a sequence of cycling protocols (charge/discharge C-rate, $\text{SOC}_{\min}\text{–}\text{SOC}_{\max}$ window, chamber temperature, rest/storage intervals).
- **Initial capacity** (Ah) and (optionally) initial internal resistance.

---

## 3. Outputs

### 3.1. Outputs of the 3D Solver (Thermal Runaway, Cascade, Electro-Thermal)

The solver produces structured time-series data (JSON / CSV), a discrete event log, 3D field recordings, and a strict conservation audit:

1. **Per-Cell Time Series**
   - Core temperatures: volume-averaged (`T_mean`), peak local (`T_max`), and smoothed observed (`T_obs`, °C).
   - Metallic shell temperatures on each face (`shell +x/-x/+y/-y/+z/-z`, °C) — directly comparable to surface thermocouples.
   - Electrical state: cell current $I(t)$, terminal voltage $U(t)$, polarization current $I_{R1}(t)$, $\text{SOC}(t)$, instantaneous and cumulative Joule and Peltier heat (W, J).
   - Chemical and phase state: degraded mass fraction (`R1`), runaway power and cumulative heat (`R2`, W and J), remaining chemical reserve (J), remaining liquid electrolyte and evaporated mass (g), generated gas mass (g), remaining electrical energy reserve (J).
   - Mechanical and thermal shell damage (`0..100%`).
2. **Venting, Shell Rupture, and Gas-Phase Time Series**
   - Internal cell pressure and pressure differential across each vent/face ($\Delta P$, Pa).
   - First vent opening / shell rupture timestamp (`first_open_s`), instantaneous open area ($\text{m}^2$), mass flow rate (kg/s), cumulative vented gas mass (kg), and advected thermal/chemical energy (J).
   - Temperature, pressure, mass, fuel-gas / electrolyte-vapor concentration, and local oxygen ($O_2$) mass in every enclosure gas volume.
   - Gas-phase combustion (`R3`) power and cumulative heat release (W, J).
3. **Discrete Event Log (Exact Physical Timestamps)**
   - Valve opening / shell rupture (`shell_rupture` / `vent_open`) with cell ID and face.
   - Runaway completion (`runaway_complete`) per cell.
   - External heater cutoff (`heater_cutoff`).
4. **3D Visualization and Replay (`BATTVIEW5`)**
   - Interactive 3D scene and compressed replay recording: volumetric cell and wall temperatures, shell damage/rupture zones, gas cloud, flow vectors, and `R3` combustion flames.
5. **Automated Conservation Ledger Audit (Every Run)**
   - Exact residuals for total energy (J), chemical energy (J), total mass (kg), and oxygen mass (kg) — verifying that no numerical energy or mass leaks occurred.

### 3.2. Outputs of Aging Models (Cyclic and Calendar)

- Capacity-retention curve $Q(N)$ / $Q(t)$ (in Ah and `% SOH`) vs. cycle count or storage time.
- Breakdown of calendar (temperature-driven) vs. cyclic (throughput-driven) degradation, and reversible vs. irreversible stock where applicable.
- Internal resistance growth $R(t)$ and resulting increase in heat generation (in coupled 3D runs).
- Error metrics against experimental data (RMS in Ah, maximum point error).

---

## 4. Performance, Accuracy, and Limitations

### 4.1. Simulation Speed (NVIDIA GeForce RTX 4060 Ti, 8 GB VRAM)

| Scenario | Problem Scale | Speed / Wall Time |
| :--- | :--- | :--- |
| Single cell (electro-thermal / HWS-ARC / FTRC) | 1 cell (cylindrical or prismatic) | **~5–20× faster than real time** (300–1200 s runs finish in seconds) |
| `4×4` module in vented enclosure (`module-4x4`) | 16 cells + 3D spatial gas mesh | **~5.3× faster than real time** (`5 s` simulated in `0.94 s`) |
| Full UL FSRI 30-cell cascade (`fsri30`) | 30 × 18650 cells, **3,582** gas volumes, **9,166** gas channels, **7,367** thermal contacts | **8.7 min** for a full `2,220 s` run (`4.3×` faster than real time; warmup `6.4×`, burst phase `1.9×`) |

- Supports both interactive 3D playback (with selectable `Balanced / Fast solve / Max speed` GPU budget or `Stop tracking` background execution) and headless batch execution for large-scale sweeps and calibration.

### 4.2. Achieved Accuracy and Numerical Rigor

- **Conservation Ledgers (across all CUDA runs, including 30-cell cascading explosions):**
  - Thermal and chemical energy residuals: **$< 1.5 \times 10^{-7}\text{ J}$** (against hundreds of kJ released).
  - Total mass and oxygen residuals: **$< 5 \times 10^{-13}\text{ kg}$**.
- **Electro-Thermal Regimes (3D CUDA, 8 commercial cell presets, 1-RC + Peltier):**
  - Surface temperature RMSE: **`0.30–0.79 K`** (e.g., `LG HG2`: `0.30 K`, `Samsung 30T`: `0.56 K`, `Kokam`: `0.41 K`, `Panasonic NCR18650B`: `0.79 K`).
- **Single-Cell Thermal Runaway (CUDA):**
  - `Panasonic NCR18650B`: `T_vent = 131.9 °C` (target `130 °C`), anoxic NREL S-FTRC energy `61.62 kJ` (`-1.18%` on `Run050`, **`+5.51%` on blind holdout `Run051`**), calendar aging at 25 °C = `1.0%/yr`.
  - `LG INR18650HG2`: HWS-ARC `T_peak = 616.6 °C` (reference `~615 °C`), NREL S-FTRC `64.44 kJ` (**`+1.7%` vs. holdout `Run104 = 63.34 kJ`**).
- **30-Cell UL FSRI Cascade (`Panasonic NCR18650B` unified):**
  - Trigger cell `B10` warmup RMSE: **`2.4 K`**.
  - 1st explosion (`B10`, 400 °C front): **`1764.4 s`** (experiment `1765 s`), peak `799.0 °C`.
  - Neighbor cell `B17` plateau (`1900–2100 s`): **`185.1 °C`** vs. experiment `185.5 °C` (RMSE **`5.9 K`**).
  - 2nd explosion (`B17`, 400 °C front): **`2131.6 s`** vs. experiment `2139 s` (**`-7.4 s`** error over >35 minutes).
- **Aging (Capacity Retention):**
  - `Kokam SLPB533459H4`: RMS **`0.013–0.018 Ah`** (independent validation on 2 physical cells).
  - `Samsung INR21700-30T`: RMS **`0.016 Ah`** (training) / **`0.094 Ah`** (unseen protocol).
  - `Panasonic NCR18650B`: RMS **`0.121–0.128 Ah`** (across 33 + 29 physical cells).
  - `LG INR18650HG2` (227 cells, KIT + McMaster): RMS **`0.088 Ah`** (train) / **`0.109 Ah`** (64 held-out cells) / **`0.224 Ah`** (36 cells on held-out regimes).

### 4.3. Limitations and Scope Boundaries

1. **Network Gas Transport, Not Full CFD**: gas flow is solved via a conservative 3D finite-volume network (pressure-driven orifice/channel transport, diffusive and convective mixing, local $O_2$, and `R3` combustion). The model does **not** resolve acoustic shock waves, fine-scale jet turbulence, or solid incandescent particle ejecta.
2. **Enclosure Polymer Burning and Post-Cascade Thermocouples**: enclosure walls model finite heat capacity, conduction, and thermal weakening, but combustion of plastic housing materials (ABS/PC) is not modeled. After multiple violent explosions, physical thermocouples frequently detach and measure flame rather than cell-can temperature; accordingly, the model's primary validated objective is predicting **whether and when venting, thermal runaway, and cascade propagation occur**.
3. **Separation of Cell Properties vs. Fixture Geometry**: fixture-specific parameters (gas-routing geometry, heater mounting, test-stand heat sinks) are not universal cell properties and must be specified for each target pack geometry.
4. **Aging Extrapolation Boundaries**: calibrated aging profiles are reliable within the tested temperature and C-rate envelopes; extrapolating to substantially different chemistries or untested extreme regimes (e.g., severe sub-zero fast charging with rapid lithium plating) requires calibration against cell-specific test data.
5. **Hardware Requirements**: full 3D simulations require an NVIDIA CUDA-capable GPU (~4–8 GB VRAM recommended for 16–30+ cell modules).
