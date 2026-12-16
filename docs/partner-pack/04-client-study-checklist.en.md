# Tungar Client Study Intake Checklist

This checklist outlines the engineering inputs we need to run a cell benchmark, pack aging & fleet spread study, or 3D thermal runaway & propagation simulation — why each item matters, and what deliverables you receive.

> **Note:** You do not need 100% of this list to start. Each table marks **Required** items versus **Recommended / Optional** items, along with the exact baseline assumptions we use when a measurement is not yet available (always disclosed transparently in the final report).

---

## 1. Choose Your Study Scope

| Scope | Study Type | Core Engineering Question Answered |
| :---: | :--- | :--- |
| **A** | **Cell Performance & Thermal Calibration** | How accurately does the cell match voltage and surface/core temperature across C-rates (`0.5C–3C`) and thermal environments (`25 °C / 45 °C`)? |
| **B** | **Pack Cycle Life & Fleet Tolerance Spread** | How many cycles/years will the pack last, which mechanism dominates degradation (`SEI / Li-plating / resistance growth`), and what is the `P5 / P50 / P95` warranty envelope? |
| **C** | **3D Thermal Runaway & Propagation Safety** | Will single-cell failure trigger cell-to-cell cascade? Do your dielectric fluid, thermal barriers, and vent paths contain it? |
| **D** | **Full Lifecycle-to-Runaway Study (A + B + C)** | How does the **worst-case aged pack** from a production batch behave under an internal short circuit (ISC) or thermal abuse in 3D? |

---

## 2. Input Data Checklist

Priority levels:
- **Required** — essential for a physically grounded simulation.
- **Recommended** — substantially improves accuracy and eliminates assumptions.
- **Optional** — refines edge cases and production-level statistics.

### Section 1. Cell Specification & Lab Logs *(Required for A–D)*

| Field / Data | Priority | Why We Need It | Fallback If Unavailable |
| :--- | :---: | :--- | :--- |
| Chemistry (`LFP`, `NMC`, `NCA`, `LCO`, `Na-ion`) & form factor (`prismatic`, `cylindrical`, `pouch`) | **Required** | Sets baseline electrochemistry, runaway kinetics, and internal heat-conduction geometry | Cannot run without this |
| Exact cell dimensions (`L×W×H` or `Ø×H`, mm) & mass (g/kg) | **Required** | Determines thermal mass, surface heat-transfer area, and pack volume | Cannot run without this |
| Nominal capacity (Ah), voltage limits (`V_min–V_max`), cell datasheet (PDF) | **Required** | Defines electrical scaling and operating bounds | Cannot run without this |
| Fresh DCIR (`mΩ` at stated SOC, temperature, and pulse duration) | **Required** | Sets Joule heating $I^2 R$ and voltage sag under load | Estimated from datasheet/analog (lower thermal accuracy) |
| Charge/discharge test logs (`0.5C / 1C / 2C / 3C`): time, current, voltage, surface temperature (CSV/XLSX) | **Recommended** | Directly calibrates OCV curve, overpotentials, and heat generation (typically achieves `< 0.3 °C` and `< 20 mV` RMSE) | Uses pre-calibrated baseline for your chemistry (noted in report) |
| **Temperature sensor location** during tests (broad face / narrow face / terminal / center) | **Required** *(if T logs provided)* | Broad face, narrow face, and terminals on prismatic/pouch cells can differ by several °C | Assumed center of the broad face |
| Casing & wrap materials (`Al`, steel, `PET/PPS`), safety vent location & burst pressure | **Recommended** *(for C, D)* | Controls shell conduction, vent opening timing, and gas jet direction | Standard casing parameters for the form factor |

---

### Section 2. Pack Geometry & Mechanical Layout *(Required for B, C, D)*

| Field / Data | Priority | Why We Need It | Fallback If Unavailable |
| :--- | :---: | :--- | :--- |
| Electrical topology (`xSyP`, e.g. `15S1P`, `16S4P`) & physical array (`cols × rows × layers`) | **Required** | Sets branch currents, cell adjacency, and thermal load distribution | Cannot simulate pack without this |
| Cell-to-cell gaps along `X / Y / Z` (mm) & cell orientation | **Required** | Defines coolant channel width and inter-cell heat transfer rate | Standard compact spacing (`2–4 mm`) assumed |
| Thermal barriers / inter-cell pads / compression plates (thickness, material or TDS: `k`, `ρ`, `Cp`) | **Recommended** *(for C, D)* | Primary lever for stopping cell-to-cell thermal propagation | Assumed no barriers (conservative worst case) |
| Enclosure internal dimensions, wall thickness & material (`Al`, steel, composite), PRV / vent port locations & diameters | **Recommended** *(for C, D)* | Sets free fluid/gas volume, pressure build-up, and flame containment | Standard sealed aluminum enclosure fitted around cells + top PRV |
| Dimensional drawing (PDF) or 3D CAD (`STEP`) | **Optional** | Eliminates ambiguity in cell placement, ports, and baffles | Simple dimensions table in mm is sufficient |

---

### Section 3. Cooling System & Medium *(Required for A–D)*

| Field / Data | Priority | Why We Need It | Fallback If Unavailable |
| :--- | :---: | :--- | :--- |
| Cooling architecture: passive air / forced air / cold plate / **dielectric immersion** (static bath or pumped) | **Required** | Changes heat rejection by an order of magnitude and fundamentally alters runaway fire risk (`0% O2` immersed vs `23% O2` air) | Required to establish thermal boundary conditions |
| **Exact coolant name or TDS** *(for liquid / immersion)*: `ρ`, `Cp`, `k`, viscosity vs `T`, boiling/flash point | **Required** *(for accurate immersion)* | Dielectric fluids vary by 1.5–2× in convective heat transfer; without TDS, predictions require an uncertainty band | Sweep across 2–4 reference fluids from our library and report the range |
| Flow regime: volumetric flow rate (`L/min`) or pump `ΔP`/power, inlet/outlet port positions & diameters | **Required** *(if pumped)* | Determines inlet-to-outlet temperature gradient across the pack | Parametric sweep (e.g. `0 / 5 / 10 / 20 L/min`) |
| Heat rejection loop: active chiller (setpoint `T_in`, continuous vs charge-only) or radiator (`W/K`, `T_amb`) | **Required** | Determines thermal stability in hot climates (`35–45 °C`) and continuous high-rate duty | Constant-temperature active chiller (`25 °C` & `45 °C`) assumed |

---

### Section 4. Duty Cycle, BMS & Batch Tolerances *(Required for A, B, D)*

| Field / Data | Priority | Why We Need It | Fallback If Unavailable |
| :--- | :---: | :--- | :--- |
| Charge profile (`CC-CV` C-rate, cut-off voltage, taper current), discharge profile (`CC` or drive-cycle CSV), rest times, `DoD` | **Required** | Drives average/peak heat load and high-rate lithium plating stress | Standard `0.5C–1C` cycling at `0–100%` or `10–90% DoD` |
| **BMS thermal derating / cut-off curve** (temperature thresholds for current step-down, cutoff, and hysteresis resume) | **Required** *(for B, D)* | Controls real-world peak temperature and accelerated aging in hot climates | Swept across representative cut-offs (e.g. `35 °C`, `45 °C`, and unprotected) |
| Ambient temperature test matrix (e.g. `25 °C` nominal, `45 °C` hot climate) & target horizon (cycles or years) | **Required** | Defines the exact study matrix | Defaults to `25 °C` & `45 °C` over `3,000–5,000` cycles |
| Production tolerances: capacity spread (`±%`), DCIR spread (`±%`), cooling maldistribution (`±%`), tab-weld fault rate (`%`) | **Optional** *(for B, D)* | Enables multi-pack fleet statistics (`50–200` virtual packs) and `P5 / P50 / P95` warranty bounds | Typical OEM tolerances (`±2%` cap, `±8%` DCIR, `±12%` flow, `5–10%` tab fault) |

---

### Section 5. Aging Reference Data *(Recommended for B, D)*

| Field / Data | Priority | Why We Need It | Fallback If Unavailable |
| :--- | :---: | :--- | :--- |
| Cycle-life measurements: `SOH (%)` and `DCIR` growth vs cycle count at 1–2 conditions (even the first `200–500` cycles help) | **Recommended** | Calibrates your cell's specific degradation rate rather than a generic chemistry curve | Uses our pre-calibrated chemistry baseline (`LFP / NMC / NCA / LCO`), clearly marked in the report |
| Calendar aging points (storage loss at `25–55 °C`, high SOC) | **Optional** | Refines rest/storage fade (important for BESS and low-utilization fleets) | Baseline calendar rate for the chemistry |

---

### Section 6. Thermal Abuse & 3D Runaway Conditions *(Required for C, D)*

| Field / Data | Priority | Why We Need It | Fallback If Unavailable |
| :--- | :---: | :--- | :--- |
| Initiation trigger & location (nail / ISC / external heater power & face / overcharge / hottest aged cell from fleet spread) | **Required** | Defines initial energy injection and failure origin in the 3D mesh | Worst-case central / hottest cell initiation |
| Initial `SOC (%)` & aging state (fresh vs aged after `N` cycles) | **Required** | Controls chemical energy release and propagation margin | `95–100% SOC` conservative worst case |
| Target safety standard / pass criterion (`GB 38031`, `UN ECE R100`, `UL 2580`, `AIS-156`, zero cascade for `X` min) | **Recommended** | Lets us report an explicit `PASS / FAIL` verdict and safety margin | Reports involved cell count, peak temperatures, vent timing, and cascade time |
| Single-cell ARC / calorimetry / abuse test data (onset T, peak T, vent gas mass/pressure) | **Optional** | Tightens exothermic energy and gas-generation calibration to your exact cell | Uses our validated runaway model for your chemistry & cell mass |

---

## 3. Preferred Data Formats

- **Test Logs:** Raw **`.csv`** or **`.xlsx`** tables (`time_s`, `current_A`, `voltage_V`, `temp_C`, `capacity_Ah`, `cycle`). **Please avoid sending test curves only as PNG/JPG screenshots** — digitizing plots introduces avoidable error.
- **Specifications:** Original **PDF** datasheets (cell datasheet, coolant TDS, BMS spec).
- **Geometry:** A dimensioned 2D sketch (PDF/PNG, in mm) or optional `STEP` file.
- **Confidentiality:** All client inputs are handled strictly under NDA and are never shared or reused across customers.

---

## 4. What You Receive (Deliverables)

| Deliverable | Contents | Scopes |
| :--- | :--- | :---: |
| **Validated Digital Cell & Pack Model** | Direct benchmark against your lab logs with explicit voltage & temperature RMSE metrics | **A, B, C, D** |
| **Structured CSV Datasets** | Time-series (`t, I, V, Ah, T_surf, T_core`); cycle-by-cycle `SOH(N)` & `DCIR(N)`; separated degradation breakdown (`SEI`, `Li-plating`, electrolyte/mechanical); fleet `P5 / P50 / P95` envelopes | **A, B, D** |
| **Engineering Report & Executive Deck (PDF)** | Trade-off matrices (fluids, flow rates, BMS thresholds, thermal barriers), hotspot maps, and actionable design recommendations | **A, B, C, D** |
| **3D Visualizations & Simulation Replay** | 3D thermal fields, coolant flow streamlines, vent rupture, gas combustion plumes, and side-by-side "protected vs unprotected" cascade comparisons | **C, D** |
| **Transparent Provenance & Uncertainty Ledger** | Clear separation of directly calibrated parameters vs baseline chemistry assumptions, plus recommended next lab tests | **A, B, C, D** |

---

## 5. Minimum Viable Kickoff Package

You can kick off an initial study immediately with just **5 items**:
1. **Cell datasheet** (PDF: chemistry, dimensions, mass, capacity, DCIR).
2. **Pack layout & spacing** (e.g. `15S1P`, `5×3` grid, `4 mm` cell gap).
3. **Cooling type & coolant TDS/name** (or passive/forced air).
4. **Charge/discharge profile & BMS thermal limit** (e.g. `1C` cycle, `35 °C` derating threshold).
5. **1–2 raw CSV lab logs** (at least `1C` charge + `1C` discharge at `25 °C` with surface temperature).
