"""One consistent statistics pass over the raw logs of the CVRP-on-Almaty experiments (December 2026).

Reads only existing logs and tables; sends nothing to any solver.

    python summarize_experiments.py                 # all tables
    python summarize_experiments.py --hgs-short     # also reruns HGS at 0.1 s and 0.5 s (needs pyvrp)

Writes CSV files to experiments/summary/. Every table gives the mean gap with a 95% percentile bootstrap
interval over instances (10 000 resamples) and, for paired comparisons, an exact two-sided Wilcoxon
signed-rank test with Holm correction inside each family of tests. With 8-16 instances per cell the
intervals are wide; read them as a warning, not as precision.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent
TOL = 1e-6


def ci95(x, n=10000, seed=0):
    x = np.asarray([v for v in x if v == v], float)
    if len(x) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    out = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        out[i] = min(1.0, running)
    return out


def paired(a, b, tol=TOL):
    """a, b: pandas Series on a common index (gap in percent, lower is better)."""
    d = (a - b).dropna()
    if d.empty:
        return dict(n=0, better=0, equal=0, worse=0, median_diff=np.nan, p=np.nan)
    nonzero = d[d.abs() > tol]
    p = 1.0 if nonzero.empty else wilcoxon(nonzero, method="exact").pvalue if len(nonzero) <= 25 else wilcoxon(nonzero).pvalue
    return dict(n=len(d), better=int((d < -tol).sum()), equal=int((d.abs() <= tol).sum()),
                worse=int((d > tol).sum()), median_diff=float(d.median()), p=float(p))


def describe(g, keys):
    rows = []
    for k, d in g:
        x = d["gap"].dropna()
        lo, hi = ci95(x)
        rows.append({**dict(zip(keys, k if isinstance(k, tuple) else (k,))), "n": len(x), "mean_gap": x.mean(),
                     "ci95_lo": lo, "ci95_hi": hi, "median_gap": x.median(), "max_gap": x.max(),
                     "at_best": int((x.abs() <= TOL).sum())})
    return pd.DataFrame(rows)


def with_holm(rows):
    t = pd.DataFrame(rows)
    if len(t):
        t["p_holm"] = holm(t["p"].fillna(1.0).to_numpy())
    return t


# ------------------------------------------------------------------ A. N = 10, 15, 20 against the exact optimum
def small(base: Path, out: Path):
    g = pd.read_csv(base / "full_2026-12-05/gaps_to_optimum_2026-12-05.csv")
    g = g.rename(columns={"repaired_gap": "gap"})
    stats = describe(g.groupby(["N", "method"]), ["N", "method"])
    stats["optimal"] = [int(g[(g.N == r.N) & (g.method == r.method)]["optimal_rep"].sum()) for r in stats.itertuples()]
    tests = []
    for n, d in g.groupby("N"):
        w = d.pivot(index="instance", columns="method", values="gap")
        for a, b in (("AE", "OR-Tools 2 s (Mac)"), ("AE", "SQBM+"), ("OR-Tools 2 s (Mac)", "SQBM+")):
            if a in w and b in w:
                tests.append(dict(N=n, a=a, b=b, **paired(w[a], w[b])))
    stats.to_csv(out / "small_vs_optimum.csv", index=False)
    with_holm(tests).to_csv(out / "small_vs_optimum_tests.csv", index=False)
    return stats, with_holm(tests)


# ------------------------------------------------------------------ B. N = 30, 50, 70 against the best known
def scaling(base: Path, out: Path):
    d = pd.read_csv(base / "scaling/scaling_per_instance.csv").rename(columns={"gap_pct": "gap"})
    stats = describe(d.groupby(["N", "time_s", "method"]), ["N", "time_s", "method"])
    tests = []
    for (n, t), x in d.groupby(["N", "time_s"]):
        w = x.pivot(index="instance", columns="method", values="gap")
        for a, b in (("Amplify AE", "OR-Tools"), ("SQBM+", "OR-Tools"), ("Amplify AE", "SQBM+"), ("OR-Tools", "HGS (cloud CPU)")):
            if a in w and b in w:
                tests.append(dict(N=n, time_s=t, a=a, b=b, **paired(w[a], w[b])))
    stats.to_csv(out / "scaling_vs_best_known.csv", index=False)
    tt = with_holm(tests)
    tt.to_csv(out / "scaling_tests.csv", index=False)
    return stats, tt


# ------------------------------------------------------------------ C. selection with shared-street penalty
def read_jsonl(path: Path):
    return [json.loads(x) for x in path.read_text().splitlines()] if path.is_file() else []


def selection(base: Path, out: Path):
    sel = base / "selection"
    rows = [r for f in ("classical.jsonl", "cloud.jsonl") for r in read_jsonl(sel / f) if "total" in r]
    alpha = json.loads((sel / "selected_alpha.json").read_text())["alpha"]
    t = pd.DataFrame(rows)
    t = t[t["total"].notna()]                                   # failed jobs (e.g. the dimod import error) carry no solution
    machine = t["selector"].isin(["ae", "sqbm", "sa"])
    t = t[~machine | (t["alpha"] == alpha)]                     # one record per machine job, at the tuned weight
    t = t.sort_values("utc").drop_duplicates(["size", "instance", "selector", "time_limit_s"], keep="last")
    t["best"] = t.groupby(["size", "instance"])["total"].transform("min")
    t["gap"] = 100 * (t["total"] / t["best"] - 1)
    t10 = t[t["time_limit_s"] == 10]
    stats = describe(t[t["time_limit_s"].isin([10, 60])].groupby(["size", "time_limit_s", "selector"]),
                     ["size", "time_limit_s", "selector"])
    expected = t.groupby("size")["instance"].nunique()
    stats["no_solution"] = [int(expected[r.size] - r.n) for r in stats.itertuples()]
    tests = []
    for n, x in t10.groupby("size"):
        w = x.pivot(index="instance", columns="selector", values="gap")
        for a, b in (("ae", "milp"), ("ae", "lns"), ("sqbm", "lns"), ("sa", "lns"), ("ae", "sqbm"), ("sqbm", "sa"), ("ae", "sa")):
            if a in w and b in w:
                tests.append(dict(size=n, a=a, b=b, **paired(w[a], w[b])))
    stats.to_csv(out / "selection_vs_best.csv", index=False)
    tt = with_holm(tests)
    tt.to_csv(out / "selection_tests.csv", index=False)
    extra = t[t["selector"].isin(["ae", "sqbm", "sa"])].groupby(["size", "selector"]).agg(
        jobs=("gap", "count"), raw_feasible_best=("best_was_raw", "mean"),
        customers_repaired_median=("customers_moved", "median"), response_s_median=("wall_s", "median")).reset_index()
    extra.to_csv(out / "selection_machine_diagnostics.csv", index=False)
    return stats, tt, extra


# ------------------------------------------------------------------ D. route recombination (ordinary CVRP)
def recombination(base: Path, out: Path):
    r = pd.read_csv(base / "selection/offline_cloud/route_pool_recombination.csv").rename(columns={"gap_pct": "gap"})
    stats = describe(r.groupby(["N", "source"]), ["N", "source"])
    tests = []
    pairs = (("savings 200 + annealer routes", "savings 200 + equal number of extra savings"),
             ("ae 10s + sqbm 10s", "savings, as many as ae+sqbm"), ("ae 10s + sqbm 10s", "savings 200"))
    for n, x in r.groupby("N"):
        w = x.pivot(index="instance", columns="source", values="gap")
        for a, b in pairs:
            tests.append(dict(N=n, a=a, b=b, **paired(w[a], w[b])))
    w = r.pivot_table(index=["N", "instance"], columns="source", values="gap")
    for a, b in pairs:
        tests.append(dict(N="all", a=a, b=b, **paired(w[a], w[b])))
    stats.to_csv(out / "route_pool_recombination_stats.csv", index=False)
    tt = with_holm(tests)
    tt.to_csv(out / "route_pool_recombination_tests.csv", index=False)
    return stats, tt


# ------------------------------------------------------------------ E. HGS at very short limits
def hgs_short(base: Path, out: Path, seeds=(1, 2, 3), limits=(0.1, 0.5)):
    import sys
    sys.path.insert(0, str(base.parents[1]))
    from reference_hgs import solve
    best = pd.read_csv(base / "scaling/scaling_per_instance.csv").drop_duplicates(["N", "instance"]).set_index(["N", "instance"])["best_known_m"]
    rows = []
    for n in (30, 50, 70):
        for e in json.loads((base.parents[1] / f"data/instances/center4km_scaling/N{n}.json").read_text()):
            for s in limits:
                for seed in seeds:
                    r = solve(e, s, None, seed)
                    rows.append(dict(N=n, instance=e["instance_idx"], limit_s=s, seed=seed, feasible=r["feasible"],
                                     gap=100 * (r["length_m"] / best[(n, e["instance_idx"])] - 1) if r["feasible"] else np.nan))
    d = pd.DataFrame(rows)
    d.to_csv(out / "hgs_short_limits_runs.csv", index=False)
    per = d.groupby(["N", "limit_s", "instance"]).agg(gap=("gap", "mean"), worst=("gap", "max"), feasible=("feasible", "sum")).reset_index()
    stats = describe(per.groupby(["N", "limit_s"]), ["N", "limit_s"])
    stats["worst_single_run"] = per.groupby(["N", "limit_s"])["worst"].max().to_numpy()
    stats["feasible_runs"] = d.groupby(["N", "limit_s"])["feasible"].sum().to_numpy()
    stats["runs"] = d.groupby(["N", "limit_s"]).size().to_numpy()
    stats.to_csv(out / "hgs_short_limits_stats.csv", index=False)
    return stats


# ------------------------------------------------------------------ F. volume of work
def volume(base: Path, out: Path):
    sel = base / "selection"
    n = lambda p: sum(1 for x in read_jsonl(p) if "error" not in x)
    rows = [
        ("AE/SQBM+ probe, N=10", "20261205_184823.jsonl", n(base / "20261205_184823.jsonl")),
        ("AE/SQBM+ full run, N=10/15/20", "20261205_191712.jsonl", n(base / "20261205_191712.jsonl")),
        ("scaling tuning (SQBM+ weights)", "scaling/tuning.jsonl", n(base / "scaling/tuning.jsonl")),
        ("scaling test 2 s", "scaling/scaling_2000ms.jsonl", n(base / "scaling/scaling_2000ms.jsonl")),
        ("scaling test 10 s", "scaling/scaling_10000ms.jsonl", n(base / "scaling/scaling_10000ms.jsonl")),
        ("selection tuning (SQBM+ weight)", "selection/tuning.jsonl", n(sel / "tuning.jsonl")),
        ("selection test: AE, SQBM+, SA", "selection/cloud.jsonl", n(sel / "cloud.jsonl")),
        ("selection classical (HiGHS, LNS)", "selection/classical.jsonl", n(sel / "classical.jsonl")),
    ]
    v = pd.DataFrame(rows, columns=["block", "log", "records"])
    v.to_csv(out / "volume_of_runs.csv", index=False)
    return v


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", type=Path, default=ROOT / "experiments/ising_pilot")
    p.add_argument("--out", type=Path, default=ROOT / "experiments/summary")
    p.add_argument("--hgs-short", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)
    for name, fn in (("A small N", small), ("B scaling", scaling), ("C selection", selection),
                     ("D recombination", recombination), ("F volume", volume)):
        print(f"\n===== {name} =====")
        res = fn(a.base, a.out)
        for t in (res if isinstance(res, tuple) else (res,)):
            print(t.round(3).to_string(index=False), "\n")
    if a.hgs_short:
        print("\n===== E HGS short limits =====")
        print(hgs_short(a.base, a.out).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
