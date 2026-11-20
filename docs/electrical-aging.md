# Charge-induced R1 aging

The terminal-charge law below is common to cell models. Its coefficient and
original capacity belong to the material, not to the solver or fixture.
Repeated charging means accepted positive charge; this does **not** establish
an abuse law for overcharge beyond rated voltage/SOC.

`contents.conversion.charge_degradation_per_nominal_charge` is a dimensionless
hazard per original nominal **positive terminal charge**. Default: **0**.
The original capacity is `contents.electrical.nominal_capacity_coulomb` in C;
3 Ah corresponds to 10800 C. It is not the remaining capacity.

For healthy stock H = A + Bc, electric aging alone gives

    H(Q+) = H(0) exp(-epsilon Q+ / Qnom)
    dH/dt = -(k_R1(T) + epsilon max(I_actual, 0) / Qnom) H

A prescribed current is integrated over the positive part of each piecewise
linear interval, including zero crossings. Voltage-limited drive uses accepted
terminal charge, not requested current. Discharge and rest do not activate this
branch and never heal damage. Thermal R1 remains independent. The electric
hazard is not multiplied by the numerical runaway-power control or limited by
the thermal access timescale.

Electric R1 feeds the existing finite precursor/inert split, unlocks the existing
ISC stock and shares the same irreversible damage. It does not create another
energy reservoir, emit gas directly or produce a separate heat source. Existing
I²R, electrical-work, chemical and thermal ledgers account for subsequent charging,
R2 and ISC. No extra state fields/checkpoint trajectory version are required.

For example epsilon=1e-4 would consume 0.0099995% healthy stock per full positive
nominal charge. This is a numerical example, **not a fitted HG2 coefficient**.
No nonzero default is introduced. The selected FSRI059 fixtures remain fresh,
with no charge-throughput aging; their chemistry and user JSON are unchanged.

Implementation:

- `electrical/charge_aging.hpp`: terminal-throughput rate.
- `chemistry/material_inventory.hpp`: finite material stocks and exact R1/R2 transfer.
- `chemistry/internal_short.hpp`: access, hazard and discharge of stored charge.
- `chemistry/conversion.hpp`: R2 heat/gas closure and operator composition.

Calibration must distinguish calendar aging, charging throughput, temperature,
SOC window and charge/discharge rates. Capacity loss is an **observation proxy**,
not a direct measurement of the model's R1 precursor or thermal-runaway risk.
The first HG2 series prepares capacity and pulse-resistance observations; it
cannot by itself identify gas combustion, vent geometry or heat capacities.
This change is not a complete OCV/SOC or reversible external-discharge model.

## Model-specific empirical calibration

The selected first-pass LG INR18650HG2 parameters are frozen in
`examples/battery-models/lg-inr18650hg2-v1.json`. The file embeds the fitted
coefficients, thermal prior, SOC-dependent electrical/heat tables, source hashes
and applicability limits; loading coefficients does not require raw run files.
KIT oil-bath coefficients and sensor interpretation live separately in
`examples/calibration/hg2-kit-oil-fixture-v1.json`.

`scripts/battery_models/aging.py` contains the common mathematical response
functions. HG2 identification scripts now call these functions. In particular,
the cycling retention is

    C/C0 = exp[-epsilon*tau*log(1+N/tau) - (N/K)^p]
    N = Q_positive / Q_original_nominal

epsilon, tau, K and p depend on the chosen model and operating conditions.
HG2's stress transforms, fitted vectors and fitting bounds stay in the HG2
adapter/profile. They are not defaults for other battery models. Calendar
retention and resistance growth also use common functions with explicit
coefficients. Changing conditions accumulates hazard increments; it does not
restore lost capacity.

The selected cycle response already includes time-related effects. Do not add
the fitted calendar loss on top of it. Likewise, empirical lost capacity is not
automatically a measured R1 stock fraction. This profile is a user-selected
development baseline, not a promoted native chemistry or overcharge law.
The existing native positive-charge R1 mechanism remains shared and unchanged.

Next qualification: couple predicted capacity/resistance/SOC with electrical
work and shell/core heat in a full replay; check held-out HG2 traces and ledgers.
Then refine cold/WLTP regimes and the 10–25 C branch transition. A different
cell model or abuse/overcharge requires its own evidence and coefficients.
