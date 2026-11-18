#!/usr/bin/env python3
"""Report independent analytical CUDA gas tests, keeping seed noise explicit."""
import argparse
import csv
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    lines = args.log.read_text().splitlines()
    header = next(line.split(",", 1)[1] for line in lines if line.startswith("ANALYTIC_HEADER,"))
    records = [line.split(",", 1)[1] for line in lines if line.startswith("ANALYTIC,")]
    raw = header + "\n" + "\n".join(records) + "\n"
    rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(io.StringIO(raw))]
    if len(rows) != 54:
        raise ValueError(f"Expected all 54 analytical comparisons, found {len(rows)}")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "ensemble.csv").write_text(raw)
    summary = []
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
    colors = {1.: "#ce6c32", .25: "#2689aa", .0625: "#24885b"}
    for row_index, nodes in enumerate((2, 4)):
        ax = axes[row_index]
        for f, color in colors.items():
            subset = [r for r in rows if r["nodes"] == nodes and r["refinement"] == f]
            total = sorted((r for r in subset if r["node"] == 0), key=lambda r: r["time_s"])
            label = f"MC refinement ×{f:g}"
            t = [r["time_s"] * 1000 for r in total]
            ax[0].errorbar(t, [r["outflow_mean_kg"] * 1e6 for r in total],
                           yerr=[2 * r["outflow_sem_kg"] * 1e6 for r in total],
                           label=label, color=color, marker="o", capsize=3)
            if f == 1.:
                ax[0].plot(t, [r["outflow_exact_kg"] * 1e6 for r in total],
                           "k--", label="Analytical (sample times)")
            final = [r for r in subset if r["time_s"] == .02]
            branches = [r for r in final if r["node"] > 0]
            error = max(abs(r["outflow_mean_kg"] / r["outflow_exact_kg"] - 1) * 100 for r in branches)
            sigma = max(r["outflow_sem_kg"] * np.sqrt(32) / r["outflow_exact_kg"] * 100 for r in branches)
            ax[1].scatter(f, error, color=color, s=60)
            ax[2].scatter(f, sigma, color=color, s=60)
            summary.append(dict(nodes=nodes, refinement=f, seeds=32, time_s=.02,
                                total_outflow_exact_mg=final[0]["outflow_exact_kg"] * 1e6,
                                total_outflow_mean_mg=final[0]["outflow_mean_kg"] * 1e6,
                                max_branch_mean_error_percent=error,
                                max_branch_single_seed_sigma_percent=sigma,
                                max_temperature_mean_error_k=max(abs(r["temperature_mean_k"] -
                                                                     r["temperature_exact_k"]) for r in final),
                                max_branch_error_all_sample_times_percent=max(
                                    abs(r["outflow_mean_kg"] / r["outflow_exact_kg"] - 1) * 100
                                    for r in subset if r["node"] > 0)))
        ax[0].set(title=f"{nodes} cells: total transferred mass; ±2 SEM", xlabel="Time, ms", ylabel="Mass, mg")
        ax[0].legend(fontsize=8)
        for a in ax[1:]:
            a.set_xscale("log")
            a.invert_xaxis()
            a.set_xlabel("Refinement factor (finer →)")
        ax[1].set(title="Worst outlet: ensemble mean error at 20 ms", ylabel="Error, % transferred mass")
        ax[2].set(title="Worst outlet: SINGLE-run scatter at 20 ms", ylabel="Sample standard deviation, %")
        for a in ax:
            a.grid(alpha=.25)
    fig.suptitle("Production CUDA MC versus exact adiabatic choked blowdown\n"
                 "32 seeds; outer step 5 ms; internal turnover tolerance and packet size refined together")
    fig.savefig(args.output / "convergence.png", dpi=150)
    report = dict(reference="closed-form, finite adiabatic reservoirs, all outlets choked",
                  directional_memory=False, reactions=False, outer_dt_s=.005,
                  passed="Analytical finite-reservoir blowdown passed" in "\n".join(lines),
                  limitation="Joint numerical refinement, not a proof of full reactive-cascade convergence. "
                             "SEM of ensemble mean is NOT single-run error.", results=summary)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
