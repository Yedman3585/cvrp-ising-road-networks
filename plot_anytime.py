#!/usr/bin/env python3
"""Figure of the anytime curves: mean gap to the best known HGS length against the time limit, one panel per N.

    ~/qubo-env/bin/python plot_anytime.py        # needs matplotlib and pandas; reads experiments/cities_cvrp/anytime_summary.csv

Makes experiments/cities_cvrp/anytime_curves_paper.png (7.1 in wide). Run `run_anytime.py summary` first.
Points: one run per instance and time limit, 4 cities x 8 instances = 32 per N; band = 95 % percentile bootstrap over instances;
open markers: fewer than all instances feasible after repair.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent
SUMMARY = ROOT / "experiments" / "cities_cvrp" / "anytime_summary.csv"
OUT = ROOT / "experiments" / "cities_cvrp" / "anytime_curves_paper.png"
STYLE = {"Amplify AE": ("#1f5fbf", "o", "-"), "SQBM+": ("#d9731a", "s", "-"),
         "OR-Tools": ("#4d4d4d", "^", "-"), "HGS, same time": ("#8a8a8a", "D", "--")}

s = pd.read_csv(SUMMARY)
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "axes.titlelocation": "left", "axes.titleweight": "regular", "savefig.dpi": 400})
sizes = sorted(s.N.unique())
fig, axes = plt.subplots(1, len(sizes), figsize=(7.1, 2.9), layout="constrained", squeeze=False)
for ax, n in zip(axes[0], sizes):
    for method, (color, marker, line) in STYLE.items():
        d = s[(s.N == n) & (s.method == method)].sort_values("time_s")
        if d.empty:
            continue
        ax.fill_between(d.time_s, d.ci_lo, d.ci_hi, color=color, alpha=0.15, linewidth=0)
        ax.plot(d.time_s, d.mean_gap_pct, color=color, ls=line, lw=1.4, label=method if n == sizes[0] else None)
        full = d.feasible == d.instances
        ax.plot(d.time_s[full], d.mean_gap_pct[full], marker, color=color, ms=4.5, ls="none")
        ax.plot(d.time_s[~full], d.mean_gap_pct[~full], marker, mfc="white", mec=color, ms=4.5, mew=1.2, ls="none")
    times = sorted(s.time_s.unique())
    ax.set_xscale("log")
    ax.set_xticks(times)
    ax.set_xticklabels([f"{t:g}" for t in times])
    ax.minorticks_off()
    ax.set_title(f"N = {n}")
    ax.margins(x=0.08, y=0.06)
    ax.set_ylim(bottom=-0.04 * ax.get_ylim()[1])
    ax.set_xlabel("time limit per run, s")
axes[0][0].set_ylabel("mean gap to best known HGS, %")
handles, labels = axes[0][0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside lower center", ncols=len(labels))
fig.savefig(OUT)
print("saved:", OUT)
