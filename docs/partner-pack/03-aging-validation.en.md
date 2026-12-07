# BatterySim — Cyclic & Calendar Aging Validation Report

This report summarizes BatterySim's capacity-retention and calendar-aging validation across **5 commercial lithium-ion cell families** and **302 physical cells** spanning cylindrical (18650, 21700, 26650) and pouch form factors, and NMC, NCA, and LFP chemistries.

---

## 1. Experimental Data Sources & Validation Splits

We separate training cells/protocols from **held-out physical cells** and **unseen operating regimes**, and keep final blind validation splits strictly sealed where noted:

| Cell Family | Form Factor & Chemistry | Nominal Capacity | Experimental Dataset & Protocol | Validation Split |
| :--- | :--- | ---: | :--- | :--- |
| **`Kokam SLPB533459H4`** | Pouch (NMC) | `0.74 Ah` | **Oxford / Artemis 40 °C** drive-cycle aging (6 physical cells) | 4 fit cells (`Cell1–3, 5`) + **2 held-out physical cells (`Cell6, Cell7`)** |
| **`Samsung INR21700-30T`** | 21700 (NCA) | `3.00 Ah` | Fast-charging cycling at 25 °C (CC 2.8C, boost, rest, negative-pulse protocols, 5 series) | 4 fit protocols + **1 unseen protocol (`1 s` negative-pulse)** + separate CC 2.8C cell check |
| **`A123 ANR26650M1-B`** | 26650 (LFP) | `2.50 Ah` | WLTP drive-cycle aging (`95k km` and `300k km` series) | 2 fit series *(independent physical holdout cell remains sealed)* |
| **`Panasonic NCR18650B`** | 18650 (NCA) | `3.25 Ah` | Multi-temperature thermal aging (62 physical cells, 1st & 2nd repeat measurements) + 25 °C calendar aging | 33 fit cells (1st & 2nd repeats) + **29 held-out physical cells** + CUDA calendar check (`≤ 1.0%/yr`) |
| **`LG INR18650HG2`** | 18650 (NMC) | `3.00 Ah` | **KIT + McMaster** multi-condition aging database (**227 physical cells**) | 127 fit cells + **64 held-out physical cells** + **36 cells on unseen regimes** + 3D CUDA coupled charge-aging check |

---

## 2. Cross-Cell Capacity Retention Summary

![Aging Cross-Cell Summary](plots/aging_cross_cell_summary.png)

| Cell Family | Fit RMS (`Ah` / `% nom.`) | Held-Out Cells RMS (`Ah` / `% nom.`) | Unseen Regime / Protocol RMS | Numerical Grid Check |
| :--- | ---: | ---: | ---: | :--- |
| **`Kokam SLPB533459H4`** (`0.74 Ah`) | **`0.013 Ah`** (`1.8%`) | **`0.018 Ah`** (`2.5%`, 2 cells) | — | Pass |
| **`Samsung INR21700-30T`** (`3.00 Ah`) | **`0.016 Ah`** (`0.5%`) | *(validated on separate CC 2.8C cell)* | **`0.094 Ah`** (`3.1%`, 1s pulse) | Pass |
| **`A123 ANR26650M1-B`** (`2.50 Ah`) | **`0.031 Ah`** (`1.2%`) | *(final cell sealed)* | — | Pass |
| **`Panasonic NCR18650B`** (`3.25 Ah`) | **`0.121 Ah`** (`3.7%`, 33 cells) | **`0.128 Ah`** (`3.9%`, 29 cells) | — | Pass (`≤ 0.100 Ah` grid diff) |
| **`LG INR18650HG2`** (`3.00 Ah`) | **`0.088 Ah`** (`2.9%`, 127 cells, median `0.060 Ah`) | **`0.109 Ah`** (`3.6%`, 64 cells, median `0.095 Ah`) | **`0.224 Ah`** (`7.5%`, 36 cells, median `0.127 Ah`) | Pass |

---

## 3. Per-Cell & Per-Protocol Breakdown

![Aging Per-Case Breakdown](plots/aging_per_case_breakdown.png)

### 3.1. `Kokam SLPB533459H4` (Pouch, Artemis 40 °C)
- Across all 4 training cells (`Cell1–3, Cell5`), capacity-retention RMSE ranges from `0.0029 Ah` (`0.4%`) to `0.0217 Ah` (`2.9%`).
- On the **2 held-out physical cells**, error stays tightly bounded: **`Cell6 = 0.0061 Ah` (`0.83%`)** and **`Cell7 = 0.0250 Ah` (`3.44%`)**, with maximum single-point error `0.036 Ah` across 123 held-out observations.

### 3.2. `Samsung INR21700-30T` (21700, Fast Charging at 25 °C)
- On the 4 training fast-charge protocols (`CC 2.8C`, `Boost`, `Boost + Rest`, `Boost + Negative Pulses`), RMSE is **`0.009–0.024 Ah` (`0.3%–0.8%` of nominal)**.
- On the **unseen `1 s` negative-pulse protocol**, RMSE is **`0.094 Ah` (`3.15%`)** (`0.071 Ah` on the smooth baseline law).

### 3.3. `Panasonic NCR18650B` (62 Physical Cells + Calendar Aging)
- Training set (33 cells, 684 observations): **`0.121 Ah` RMSE** (`bias = +0.007 Ah`).
- Same 33 cells, 2nd repeat (686 observations): **`0.122 Ah` RMSE**.
- **29 separate physical cells** (622 observations): **`0.128 Ah` RMSE** (`3.9%` of nominal), demonstrating virtually zero generalization drop between training and held-out cells (`0.121 → 0.128 Ah`).
- **Calendar aging (native CUDA)**: Arrhenius `R1` degradation kinetics in the unified `Panasonic NCR18650B` preset yield **`0.75%–1.00% / year`** at 25 °C storage while preserving full thermal runaway fidelity.

### 3.4. `LG INR18650HG2` (227 Physical Cells, KIT + McMaster + 3D CUDA Coupled Check)
- Across **127 training cells**: `0.088 Ah` aggregate RMSE (median per-cell `0.060 Ah`).
- Across **64 held-out physical cells**: **`0.109 Ah` aggregate RMSE** (median per-cell `0.095 Ah`), improving over the prior smooth baseline (`0.153 Ah`).
- Across **36 cells on unseen operating regimes**: `0.224 Ah` aggregate RMSE (median `0.127 Ah`), illustrating the expected accuracy boundary when extrapolating outside trained temperature/C-rate regimes.
- **Native 3D CUDA coupled charge-aging check**: Verified in `battery_sim_battery_catalog_test` (2C charging for 180 s with `1-RC` relaxation + charge-throughput `R1` aging: `dSOC = 0.0952`, `dD_cycle = 8.88×10⁻⁵`, `inert_SEI_share = 98.6%`, `Joule = 215.9 J`, strict energy conservation `< 10⁻⁸ J`).

---

## 4. How Aging Works Across Two Timescales (and Scope Notes)

1. **Two timescales working together**:
   - **Long-term cycle-life predictor (months–years, hundreds to thousands of cycles — Sections 2–3 above)**: rapidly evaluates capacity fade $Q(N)$ / `SOH` from a usage profile (C-rate, SOC window, temperature, rest/storage pauses), calibrated on 300+ long-term test cells. Running a millisecond-step 3D thermal/gas mesh over 1,000+ cycles is unnecessary when only cycle-life capacity fade is needed.
   - **Short-term 3D CUDA coupled aging (seconds–hours, inside the 3D solver)**: tracks real-time temperature-driven calendar aging (Arrhenius `R1`) and charge-throughput resistance/SEI growth during live load, storage, or thermal-runaway runs with strict energy and mass conservation.
   - **Handoff between them**: the accumulated degradation state (`aging_fraction`) predicted after $N$ cycles can be passed directly as the initial state of any 3D cell or pack simulation to evaluate how an **aged** battery behaves under high load or thermal runaway.
2. **Validation transparency**: Development transfer splits (`Kokam`, `Samsung 30T`, `NCR18650B`, `HG2`) were evaluated during model development; final sealed holdout sets (e.g., `A123`) remain unopened. Larger point errors (`0.3–0.8 Ah`) occur primarily at steep end-of-life knee points or untested sub-zero fast-charging regimes outside the calibrated envelope.
