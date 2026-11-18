"""Compare conditioned production-CUDA suffixes; never fit physics parameters."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(directory):
    meta = json.loads((directory / "manifest.json").read_text())
    rows = [json.loads(line) for line in (directory / "observations.ndjson").read_text().splitlines() if line]
    # Keep last sample when termination repeats an observation at the same time.
    rows = list({row["time_s"]: row for row in rows}.values())
    t = np.array([row["time_s"] for row in rows])
    gas = np.array([row["gas"] for row in rows])
    cells = np.array([row["cells"] for row in rows])
    fields = {
        "gas_mass_kg": gas[:, :, 0].sum(axis=1),
        "gas_sensible_j": gas[:, :, 1].sum(axis=1),
        "gas_chemical_j": gas[:, :, 2].sum(axis=1),
        "r3_released_j": gas[:, :, 4].sum(axis=1),
        "oxygen_consumed_kg": gas[:, :, 7].sum(axis=1),
        "maximum_gas_temperature_k": gas[:, :, 5].max(axis=1),
        "maximum_pressure_pa": gas[:, :, 6].max(axis=1),
        "r2_released_j": cells[:, :, 2].sum(axis=1),
        "film_heat_j": np.array([row["film_heat_j"] for row in rows]),
        "rupture_mass_kg": np.array([sum(p[2] for p in row["ruptures"]) for row in rows]),
        "rupture_enthalpy_j": np.array([sum(p[3] for p in row["ruptures"]) for row in rows]),
    }
    for key in ("r2_released_j", "r3_released_j", "oxygen_consumed_kg", "rupture_mass_kg", "rupture_enthalpy_j"):
        fields[key] = fields[key] - fields[key][0]
    for i, c in enumerate(meta["cells"]):
        if c["battery"]:
            fields[f"{c['id']}_temperature_k"] = cells[:, i, 0]
    status_path = directory / "result.json"
    if not status_path.exists():
        status_path = directory / "failure.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {"status": "running"}
    return {"name": directory.name, "meta": meta, "t": t, "fields": fields, "status": status,
            "scenario_sha256": hashlib.sha256((directory / "scenario.json").read_bytes()).hexdigest(),
            "max_residuals": {key: max(abs(row[key]) for row in rows) for key in
                              ("mass_residual_kg", "thermal_residual_j", "chemical_residual_j", "oxidizer_residual_kg")}}


def main(root):
    runs = [load(p.parent) for p in sorted(root.glob("*/manifest.json"))
            if json.loads(p.read_text())["mode"] == "suffix"]
    if not runs:
        raise ValueError("No suffixes recorded")
    if len({run["scenario_sha256"] for run in runs}) != 1:
        raise ValueError("Different physics/geometry sources")
    if any(not run["meta"]["initial_state_identical"] for run in runs):
        raise ValueError("Unverified restart state")
    start = runs[0]["t"][0]
    if any(abs(run["t"][0] - start) > 1e-8 for run in runs):
        raise ValueError("Different conditioning times")
    end = min(run["t"][-1] for run in runs)
    grid = np.linspace(start, end, max(2, min(2001, int((end-start)/.01)+1)))
    reference = min((r for r in runs if r["meta"]["gas_method"] == "network"),
                    key=lambda r: r["meta"]["refinement"], default=None)
    if reference is None:
        raise ValueError("No network comparison (not automatically a converged reference)")
    interpolated = {r["name"]: {k: np.interp(grid, r["t"], v) for k, v in r["fields"].items()} for r in runs}
    target = interpolated[reference["name"]]
    report = {"conditioned_numeric_audit": True, "experimental_validation": False,
              "start_s": start, "common_end_s": end, "comparison_run": reference["name"],
              "reference_time_convergence_proven": False, "runs": {}}
    for run in runs:
        entry = {"status": run["status"]["status"], "reached_s": run["t"][-1],
                 "target_s": run["meta"]["target_time_s"], "max_residuals": run["max_residuals"], "metrics": {}}
        for name, values in interpolated[run["name"]].items():
            delta = values - target[name]
            entry["metrics"][name] = {"initial": float(values[0]), "final_common": float(values[-1]),
                "max_abs_difference": float(np.max(np.abs(delta))), "rmse": float(np.sqrt(np.mean(delta**2)))}
        report["runs"][run["name"]] = entry
    (root / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    with (root / "comparison.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["run", "time_s", *target.keys()])
        for run in runs:
            data = interpolated[run["name"]]
            for i, t in enumerate(grid):
                writer.writerow([run["name"], t, *(data[k][i] for k in target)])
    primary = max((k for k in target if k.endswith("_temperature_k") and k.startswith("B")),
                  key=lambda k: target[k][0])
    neighbors = sorted((k for k in target if k.endswith("_temperature_k") and k.startswith("B") and k != primary),
                       key=lambda k: target[k].max(), reverse=True)[:2]
    keys = [primary, *neighbors, "r3_released_j", "rupture_mass_kg", "film_heat_j"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, key in zip(axes.flat, keys):
        for run in runs:
            values = interpolated[run["name"]][key]
            if key.endswith("temperature_k"):
                values = values - 273.15
            ax.plot(grid - start, values, label=run["name"], linewidth=1.3)
        ax.set_title(key.replace("temperature_k", "temperature_C"))
        ax.set_xlabel("Seconds after common checkpoint")
        ax.grid(alpha=.25)
    axes.flat[0].legend(fontsize=7)
    fig.suptitle("Conditioned numerical comparison — not experimental validation")
    fig.tight_layout()
    fig.savefig(root / "comparison.png", dpi=150)
    plt.close(fig)
    print(json.dumps({"common_duration_s": end-start, "comparison": reference["name"],
                      "status": {r["name"]: r["status"]["status"] for r in runs}}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
