#!/usr/bin/env python3
"""Diagnostics and figure for the N = 30/50/70 scaling run (see run_scaling.py). Sends nothing.

    python analyze_scaling.py            # needs numpy, pandas, scipy, matplotlib

Writes scaling_diagnostics.csv and scaling_gap_vs_N.png next to the logs:
paired per-instance comparisons, how much the capacity repair changes each best solution,
and the gap left after re-ordering the stops inside every route optimally.
"""
from __future__ import annotations

import argparse
import json
from itertools import permutations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent
SIZES, TIMES_S = (30, 50, 70), (2, 10)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def checked_length(entry: dict, routes: list[list[int]]) -> float:
    demands, D = entry["demands_list"], entry["dist_matrix"]
    assert sorted(c for r in routes for c in r) == list(range(1, len(demands) + 1))
    assert len(routes) <= entry["num_vehicles"]
    assert all(sum(demands[c - 1] for c in r) <= entry["vehicle_capacity"] for r in routes)
    return sum(D[a][b] for r in routes if r for a, b in zip([0, *r], [*r, 0]))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--logs", type=Path, default=ROOT / "experiments/ising_pilot/scaling")
    p.add_argument("--instances", type=Path, default=ROOT / "data/instances/center4km_scaling")
    p.add_argument("--out", type=Path, default=None, help="output folder (default: the log folder)")
    args = p.parse_args()
    out = args.out or args.logs
    out.mkdir(parents=True, exist_ok=True)

    entries = {(n, e["instance_idx"]): e for n in SIZES
               for e in json.loads((args.instances / f"N{n}.json").read_text())}
    refs = read_jsonl(args.instances / "reference_hgs.jsonl")
    best, hgs = {}, {}
    for r in refs:
        key = (r["size"], r["instance"])
        best[key] = min(best.get(key, np.inf), r["length_m"])
        hgs[(*key, r["variant"])] = r["length_m"]

    cache: dict = {}

    def best_order(key: tuple, stops: list[int]) -> float:     # routes hold at most 6 stops
        D, memo = entries[key]["dist_matrix"], (key, frozenset(stops))
        if memo not in cache:
            cache[memo] = min(sum(D[a][b] for a, b in zip((0, *q), (*q, 0))) for q in permutations(stops))
        return cache[memo]

    rows, points = [], []
    for seconds in TIMES_S:
        for r in read_jsonl(args.logs / f"scaling_{seconds * 1000}ms.jsonl"):
            if "error" in r:
                continue
            key = (r["size"], r["instance"])
            entry, ref = entries[key], best[key]
            usable = [s for s in r["solutions"] if s["repaired_routes"]]
            raw = [s["raw_m"] for s in r["solutions"] if s["raw_feasible"]]
            row = {"N": r["size"], "time_s": seconds, "solver": r["solver"], "instance": r["instance"],
                   "solutions": len(r["solutions"]), "raw_feasible": len(raw), "usable": len(usable),
                   "raw_gap_pct": 100 * (min(raw) / ref - 1) if raw else np.nan,
                   "execution_s": r.get("execution_s"), "response_s": r.get("response_s")}
            if usable:
                for s in usable:
                    assert abs(checked_length(entry, s["repaired_routes"]) - s["repaired_m"]) < 1e-3
                top = min(usable, key=lambda s: s["repaired_m"])
                before = {c: k for k, route in enumerate(top["routes"]) for c in route}
                after = {c: k for k, route in enumerate(top["repaired_routes"]) for c in route}
                reordered = min(sum(best_order(key, x) for x in s["repaired_routes"] if x) for s in usable)
                row.update(gap_pct=100 * (top["repaired_m"] / ref - 1),
                           gap_reordered_pct=100 * (reordered / ref - 1),
                           moved_by_repair=sum(before[c] != after[c] for c in before),
                           best_was_raw_feasible=top["raw_feasible"])
            rows.append(row)
            name = {"ae": "Amplify AE", "sqbm": "SQBM+ (repaired)"}[r["solver"]]
            points.append((seconds, r["size"], name, r["instance"], row.get("gap_pct", np.nan)))
            if r["solver"] == "ae":
                points.append((seconds, r["size"], "OR-Tools", r["instance"], 100 * (r["ortools_m"] / ref - 1)))
                points.append((seconds, r["size"], "HGS", r["instance"],
                               100 * (hgs[(*key, f"matched_{seconds}s")] / ref - 1)))

    table = pd.DataFrame(rows).sort_values(["N", "time_s", "solver", "instance"])
    table.to_csv(out / "scaling_diagnostics.csv", index=False)
    P = pd.DataFrame(points, columns=["t", "N", "method", "instance", "gap"])
    print(P.dropna().groupby(["N", "t", "method"]).gap.agg(["count", "mean", "max"]).round(2).to_string())
    print("\nmeans per solver")
    columns = ["gap_pct", "gap_reordered_pct", "moved_by_repair", "best_was_raw_feasible"]
    print(table.groupby(["N", "time_s", "solver"])[columns].mean().astype(float).round(2).to_string())

    print("\npaired per instance: A better / tie / B better, exact Wilcoxon p")
    wide = P.pivot_table(index=["N", "t", "instance"], columns="method", values="gap")
    for (n, t), g in wide.groupby(level=["N", "t"]):
        for a, b in (("Amplify AE", "OR-Tools"), ("SQBM+ (repaired)", "OR-Tools"), ("Amplify AE", "SQBM+ (repaired)")):
            d = (g[a] - g[b]).dropna()
            pv = wilcoxon(d).pvalue if (d.abs() > 0.01).any() else np.nan
            print(f"N={n} {t:2d} s  {a} vs {b}: {(d < -0.01).sum()}/{(d.abs() <= 0.01).sum()}/{(d > 0.01).sum()}  p={pv:.3f}")

    styles = {"Amplify AE": ("#0072B2", "o", -2.4), "SQBM+ (repaired)": ("#D55E00", "s", -0.8),
              "OR-Tools": ("#7F7F7F", "^", 0.8), "HGS": ("#000000", "D", 2.4)}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True, layout="constrained")
    for ax, t in zip(axes, TIMES_S):
        for name, (color, marker, shift) in styles.items():
            g = P[(P.t == t) & (P.method == name)].dropna()
            ax.scatter(g.N + shift, g.gap, s=9, marker=marker, color=color, alpha=0.35, linewidths=0)
            mean = g.groupby("N").gap.mean()
            ax.plot(mean.index + shift, mean.values, marker=marker, ms=5, color=color, label=name)
        ax.set_title(f"Solver limit {t} s", loc="left", fontsize=9)
        ax.set_xticks(SIZES)
        ax.set_xlim(24, 76)
        ax.set_xlabel("Customers N")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Gap to best known, %")
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(out / "scaling_gap_vs_N.png", dpi=300)
    print("\nwritten to", out)


if __name__ == "__main__":
    main()
