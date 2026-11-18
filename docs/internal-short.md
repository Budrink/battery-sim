# R1-driven internal short (optional, not calibrated)

## Degradation-limited stochastic breakdown (candidate, 2026-11-16)

Opt in with `internal_short.degradation_limited: true`, together with enabled
shared-cell ISC and positive explicit `full_charge_energy_j`. `seed` defaults
to 20261116 and selects a reproducible realization; it is not a fitted material
constant. Existing profiles keep the preceding deterministic law when omitted.

Let `e = E_full/m0`, `Bc_i` be protected charged material, and `E_i` the total
remaining paid electrical reserve. The accessible reserve is
`A_i = max(0, E_i - e*Bc_i)`. R1 reduces Bc and unlocks electrical energy;
paid charging increases both Bc and E. R2 retains its separate chemical reserve
and does not spend E. No second energy reservoir or fast/slow fitted fraction is
needed. The electrical reserve unlocked by R1 is retained regardless of the R1
chemical byproduct split or subsequent R2 consumption: electrical accessibility
here means charged equivalent mass, not the instantaneous R2 precursor mass.
This is an explicit reduced-model assumption.

Before breakdown, the cell-level event intensity is
`lambda = sum_i[(A_i/E_full)*g(D_i)] / tau`, with the existing R1 gate and ISC
energy timescale tau. Thus degradation controls both path formation and the
amount available to that path. Reusing tau for the event attempt scale avoids a
new fitted timescale but is a modeling hypothesis, not an established material
law. Probability over an interval is `1-exp(-integral(lambda dt))`.

One Exp(1) threshold is drawn from a stable hash of cell ID and seed. Integrated
hazard crosses that threshold once; the conducting path remains latched.
Afterward `P = sum(A_i)*sum(f_i*g_i)/tau`; debits are proportional to A_i and
heat is distributed along the existing volume-weighted conducting paths.
Protected Bc is never discharged. The accessible pool decays rapidly, while
continuing R1 supplies its slower tail. There is no separate extinction law for
conductivity, prescribed tail duration, temperature support or hidden energy loss.

Two half-discharge stages surround the existing R1/R2/charging operator. Each
stage freezes its input rate, integrates hazard with an exact within-stage
crossing, and heats only for the remaining time. Coupled evolving-rate accuracy
still requires timestep convergence; it is not exact for arbitrary thermal steps.
Rates are summed by physical mass fraction, not number of nodes. One additional
scalar reduction uses the existing per-cell GPU blocks; no host readback or gas
network reconstruction is introduced. The heat-step bound uses accessible charge plus the exact frozen-R1 upper
bound on charge unlocked during its horizon, plus the existing upper bound on
paid charging. Protected energy cannot force permanently tiny thermal steps.
The minimum physical step and all heat/mass/chemical ledger checks stay fixed.

Checkpoint v10 wraps the previous constitutive header, records mode/seed/cell
identity, and stores the event clock in the transactional thermal state. Retry
and restart preserve the event. Mixing old and new laws is rejected. Old modes
still read/write the v2-v9 thermal byte layout; archived files are not rewritten.
The probe reports accessible charge, hazard and threshold as well as actual
common-reservoir ISC power. This option is a candidate and is not yet FSRI-validated.


## Connected electrical reservoir (diagnostic option, 2026-11-15)

`internal_short.shared_cell_reservoir: true` selects a reduced common-voltage
parallel-shunt network inside ONE battery. It requires enabled ISC and explicit
`full_charge_energy_j`. It does not connect different batteries. Omitted/false
retains the local-reservoir law below, including old checkpoint compatibility.

For physical volume fractions `f_i`, local gates `g_i`, and total charge `E`:

- `G = sum(f_i*g_i)`, `dE/dt = -E*G/tau`.
- `P_i = E*f_i*g_i/tau`: heat appears at conducting paths, not intact volumes.
- Every bookkeeping reserve is debited by the same fraction. Heat is credited
  separately, so local charge depletion is NOT local heat release.
- Two half-discharge operators surround material conversion/paid charging.
  Gate exposure integrates the frozen-temperature R1 trajectory. Total energy
  decay is exact without charging under that assumption; heat partition for
  time-varying relative gates is a convergent split approximation.
- No maximum-over-pixels trigger: splitting a region into smaller identical
  volumes preserves its conductance. A single tiny path is NOT assumed to
  discharge a cell instantly. Collector series resistance and contact topology
  are not resolved by this reduced network; this is not a validated ISC circuit.

Fixed per-object GPU reductions own the common reserve and discharge. No new
per-step CPU readback or mutable shared host state. Candidate/retry isolation is
unchanged. The local step bound uses the COMMON charge, so a depleted hot voxel
cannot bypass the heat-increment bound while drawing remote charge.
Checkpoint v9 records the per-object connected-mode flags, rejects v8/local
states and mismatched modes; old local models still write v6/v7/v8 unchanged.
Cumulative local ISC heat is `released_energy_j - gross_reaction_energy_j` in
connected mode; the probe evaluates power using the actual total cell reserve.

The option is available in Models / Internal short. No temperature floor,
prescribed burst time, EMI loss fraction, or additional R1/R2 species is added.

## Original local-reservoir mode

The existing irreversible R1 degradation has two effects: it supplies chemical
precursor to R2 and opens a local discharge path for stored electrical energy.
There is no second degradation variable or new material species.

In the editor: **Models / Internal short (R1)**.
In a battery model: `contents.conversion.internal_short`:

```json
{"enabled": true, "onset_degradation": 0.3,
 "full_degradation": 0.5, "discharge_time_s": 3.0}
```

These are diagnostic defaults, not fitted material properties. The first two
fields are fractions of the original reactive stock degraded by R1 (the editor
shows percentages). Between these thresholds the discharge gate grows linearly
from zero to one. The time is an **energy decay timescale**, not a resistance in
ohms or the duration of the complete thermal event.

For each thermal volume, with `D = degraded_mass / initial_reactive_mass`:

- `g(D) = clamp((D - onset) / (full - onset), 0, 1)`.
- `dE_charge/dt = -g(D) E_charge / tau` without external charging.
- `P_short = g(D) E_charge / tau`, deposited locally in the solid.
- For frozen temperature, integrate the gate analytically along the R1 trajectory
  `D(t) = D0 + H0 (1 - exp(-k1 t))`; use exponential charge decay.
  The existing runtime reaction-speed multiplier scales both rates.

At full conductance 95% of charge energy releases in about `3*tau`. R2 consumes
only chemical precursor in this mode; its kinetics and R3 are unchanged. Slow R1
feed can sustain R2 after the short, but **there is no 600 C temperature floor**.
Whether a shoulder develops follows from heat generation and losses and requires
a fresh experimental fit. R1 alone is not a validated battery lifetime/SOH metric.

## Conservation and compatibility

### Independent electrical capacity

New/migrated models set `contents.conversion.full_charge_energy_j` to the
whole-cell electrical energy at full charge. The editor displays **kJ/cell**.
Initial reserve is this value times `charged_fraction`, distributed over thermal
volumes. `net_heat_j_per_kg` now controls only intrinsic R2 chemistry; changing
reactive mass or R2 heat does not change the specified full-charge energy.
Charging costs `full_charge_energy_j / mass_kg` per converted kg, bounded by
the existing terminal-work budget. Zero electrical capacity is supported.

With this field present, healthy charged and uncharged material both use
`reactant_cp`; only R1-released precursor uses `activated_cp`. Consequently
charging/discharging alone cannot change heat capacity. Evaporation, chemical
conversion, and ejected mass still can. Reference contents capacity means the
healthy material baseline; initial aged precursor still adds its explicit
composition correction. These are not additional adjustable loss mechanisms.

Absence preserves legacy energy and capacity semantics, including the original
v7 ISC behavior. The editor warns and offers an explicit migration button; it
never rewrites old files automatically. Migration copies the old full-charge
energy, but users must review material capacity before running. New independent
models use CUDA checkpoint v8 and reject v6/v7 states or different energy values.

The following paragraph describes the original legacy initialization; the
independent field above supersedes its common energy scale when present.

The charge is the existing `precursor_charge_energy_j` reserve, initialized from
the initial charged fraction and existing energy scale. No new charge energy is
added. R1 no longer sterilizes this electrical reserve and R2 no longer consumes
it. Initial charge and any paid external charging bound total short heat.
Discharged healthy charged stock returns to the uncharged classification, without
creating R2 precursor or changing total healthy mass. Continued charging is split
symmetrically with discharge and remains paid by the electrical-work ledger.

Short heat generates neither gas mass nor gas fuel directly; it can drive existing
thermal chemistry and evaporation. Thermal `released_energy_j` includes short
heat; probe `R2_j`/`R2_w` exclude it, and `internal_short_j`/`internal_short_w`
report it separately. The calibration monitor plots a separate short-power curve.

Absent/disabled means the legacy charge-through-R2 behavior. Existing examples
are not rewritten. Enabled checkpoints use CUDA state v7 and reject incompatible
short laws or legacy states; start from zero when changing the energy semantics.
No extra per-step GPU kernels, host transfers, or reaction substeps are introduced.
A full electrical circuit with explicit internal short resistance is not modeled
by this effective discharge law.
