"""Summarize GPU sweep qualification without treating conservation as accuracy."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median


def summarize(directory: Path) -> dict:
    cases = []
    for path in sorted(directory.glob("scan-*.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            row["source"] = path.name
            cases.append(row)
    accuracy = []
    for step in sorted({r["step_s"] for r in cases}):
        for cap in sorted({r["sweep_budget"] for r in cases}):
            rows = [r for r in cases if r["step_s"] == step and r["sweep_budget"] == cap]
            if not rows:
                continue
            t = max(r["temperature_bound_4sem"] for r in rows)
            p = max(r["pressure_bound_4sem"] for r in rows)
            accuracy.append(dict(
                step_s=step, sweep_budget=cap, cases=len(rows),
                max_temperature_bound_4sem=t, max_pressure_bound_4sem=p,
                worst_temperature_case=max(rows, key=lambda r: r["temperature_bound_4sem"])["source"],
                worst_pressure_case=max(rows, key=lambda r: r["pressure_bound_4sem"])["source"],
                max_balance_error=max(r["max_balance_error"] for r in rows),
                saturated_visits=sum(r["saturated_visits"] for r in rows),
                passes_one_percent=t <= .01 and p <= .01,
            ))
    timing = []
    for kind in ("cold", "hot"):
        runs = [json.loads(p.read_text()) for p in directory.glob(f"{kind}-*.json")]
        for cap in sorted({r["gas_sweep_budget"] for r in runs}):
            rows = [r for r in runs if r["gas_sweep_budget"] == cap]
            timing.append(dict(
                state=kind, sweep_budget=cap, repeats=len(rows),
                median_realtime=median(r["realtime"] for r in rows),
                min_realtime=min(r["realtime"] for r in rows),
                median_wall_s=median(r["wall_s"] for r in rows),
                max_requested_sweeps=max(r["last_mc_requested_sweeps"] for r in rows),
                max_mass_residual_kg=max(abs(r["mass_residual_kg"]) for r in rows),
                max_thermal_residual_j=max(abs(r["thermal_residual_j"]) for r in rows),
            ))
    return dict(
        accuracy=accuracy, full_core_timing=timing,
        temperature_comparison="absolute Kelvin, ensemble mean plus 4 SEM",
        reference="independently refined infinitesimal-parcel network; not an experimental fit",
        warning="Short cold/synthetic-hot timing is not a full cascade or validation.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.directory), indent=2, allow_nan=False))
