#!/usr/bin/env python3
"""Route selection with the shared-street penalty (N = 70, lam = 8, instances 0-7): AE, SQBM+ and SA in all four cities, one protocol.

Why: AE had been run in every city, SQBM+ and SA only in Almaty and only at lam = 0.5. Here every machine gets the same pools (full pool and the
400-route LP-pruned pool), the same 8 instances and 10 s, and its own constraint weight alpha chosen in each city on the city's own tuning
instances (N = 50, confirm-set instances 16-19, which no test run uses), by the rule of run_lambda8.py.

    ~/qubo-env/bin/python run_city_selectors.py check                      # offline: sizes of the models
    ~/qubo-env/bin/python -u run_city_selectors.py tune                    # AE and SQBM+: 3 alphas x 4 instances x 4 cities x 2 solvers = 96 cloud jobs
    ~/qubo-env/bin/python run_city_selectors.py select                     # prints and stores the chosen alpha per city and solver
    ~/qubo-env/bin/python -u run_city_selectors.py test --solvers sqbm     # SQBM+ on both pools: 4 cities x 8 x 2 = 64 cloud jobs
    ~/qubo-env/bin/python -u run_city_selectors.py test --solvers sa       # local SA on the same QUBO, one core, 10 s: 64 jobs (needs `pip install dwave-samplers`)
    ~/qubo-env/bin/python -u run_city_selectors.py test --solvers ae       # only if a city chose alpha != 2: AE at the new alpha (the old runs stay valid at alpha = 2)
    ~/qubo-env/bin/python run_city_selectors.py report                     # % above ALNS, wins, paired tests, all four cities

SA uses the alpha chosen for SQBM+ (same QUBO weighting). Results: experiments/cities_2026-12-11/selectors/<city>/{tuning,full,pruned}.jsonl and selected_alpha.json;
AE results at alpha = 2 from the earlier runs (ae/<city>/cloud.jsonl, ae/<city>_pruned/cloud.jsonl, and for Almaty ising_pilot/selection_lam8, ising_pilot/pruning) are reused.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import run_city_ae as ca
import run_pruning as pr
import run_selection as rs
from run_cities_cvrp import boot, holm

ROOT = ca.ROOT
CITIES = ("almaty", "newyork", "london", "tokyo")
OUT = ca.RESULTS / "selectors"
ALPHAS = (2.0, 8.0, 32.0)             # as in run_lambda8.py (2 was chosen for AE at lam = 8 in Almaty)
TUNE_SIZE, TUNE_INSTANCES = 50, [16, 17, 18, 19]
TEST_INSTANCES = list(range(8))
POOLS = ("full", "pruned")
SOLVER_NAMES = {"ae": "AE", "sqbm": "SQBM+", "sa": "SA"}
RUN_ARGS = SimpleNamespace(sqbm_maxout=100, sa_sweeps=500, sa_reads=10)


def city_problems(city, size, instances):
    instdir, graphfile = ca.city_paths(city)
    return list(rs.load_problems(instdir, [size], instances, ca.LAM, graphfile))


def pooled(items, pool):
    for key, prob in items:
        yield key, (pr.restrict(prob, "lp") if pool == "pruned" else prob)


def good(path):
    return [r for r in rs.read(path) if "error" not in r and r.get("total") is not None]


def selected(city):
    path = OUT / city / "selected_alpha.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def load_keys():
    from run_cloud_tests import load_keys as load
    print("keys found:", ", ".join(load(Path(ARGS.keys).expanduser())))


# ------------------------------------------------------------------ steps
def check(args):
    for city in args.city:
        for pool in POOLS:
            for key, prob in pooled(city_problems(city, ca.SIZE, TEST_INSTANCES[:1]), pool):
                prob.model(ca.ALPHA)
                print(f"{city:8s} {pool:6s} N={key[0]} #{key[1]}: {len(prob.columns)} route variables, K={prob.K}")


def tune(args):
    load_keys()
    for city in args.city:
        path = OUT / city / "tuning.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        for solver in args.solvers:
            print(f"\n=== {city}: tuning alpha for {solver}")
            jobs = ((k, q, solver, ca.SECONDS, a) for a in ALPHAS for k, q in city_problems(city, TUNE_SIZE, TUNE_INSTANCES))
            rs.run_jobs(path, jobs, RUN_ARGS)


def choose(rows, solver):
    mine = [r for r in rows if r["selector"] == solver]
    best = {i: min(r["total"] for r in mine if r["instance"] == i) for i in {r["instance"] for r in mine}}
    table = []
    for a in ALPHAS:
        sub = [r for r in mine if r["alpha"] == a]
        if len(sub) < len(TUNE_INSTANCES):
            return None, f"{solver}: alpha {a:g} has {len(sub)}/{len(TUNE_INSTANCES)} finished tuning jobs"
        table.append((-sum(bool(r.get("best_was_raw")) for r in sub), float(np.mean([r["total"] / best[r["instance"]] for r in sub])), a))
    return min(table)[2], "; ".join(f"alpha {a:g}: raw-feasible {-n}/{len(TUNE_INSTANCES)}, relative objective {m:.4f}" for n, m, a in table)


def select(args):
    for city in args.city:
        rows = good(OUT / city / "tuning.jsonl")
        chosen = selected(city)
        for solver in ("ae", "sqbm"):
            alpha, note = choose(rows, solver)
            print(f"{city:8s} {solver:5s} {note}" + ("" if alpha is None else f"  -> alpha {alpha:g}"))
            if alpha is not None:
                chosen[solver] = alpha
        if chosen:
            (OUT / city).mkdir(parents=True, exist_ok=True)
            (OUT / city / "selected_alpha.json").write_text(json.dumps(chosen, indent=1))


def test(args):
    load_keys() if any(s != "sa" for s in args.solvers) else None
    for city in args.city:
        alphas = selected(city)
        if "sqbm" not in alphas or "ae" not in alphas:
            raise SystemExit(f"{city}: run tune and select first")
        for pool in args.pools:
            path = OUT / city / f"{pool}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            for solver in args.solvers:
                alpha = alphas["ae"] if solver == "ae" else alphas["sqbm"]
                if solver == "ae" and alpha == ca.ALPHA and legacy_ae(city, pool):
                    print(f"{city} {pool}: AE at alpha {alpha:g} is already in {legacy_ae(city, pool).name}; nothing to run")
                    continue
                print(f"\n=== {city}, {pool} pool, {solver}, alpha {alpha:g}")
                items = pooled(city_problems(city, ca.SIZE, TEST_INSTANCES), pool)
                rs.run_jobs(path, ((k, q, solver, ca.SECONDS, alpha) for k, q in items), RUN_ARGS)


# ------------------------------------------------------------------ report
def legacy_ae(city, pool):
    if city == "almaty":
        path = ROOT / "experiments/ising_pilot" / ("selection_lam8" if pool == "full" else "pruning") / "cloud.jsonl"
    else:
        path = ca.RESULTS / "ae" / (city if pool == "full" else f"{city}_pruned") / "cloud.jsonl"
    return path if path.is_file() else None


def baselines(city):
    alns, highs = {}, {}
    for folder in (ca.RESULTS / city, ca.RESULTS / f"{city}_pool"):
        for r in rs.read(folder / "results.jsonl"):
            if r.get("total") is None or r["size"] != ca.SIZE or r["lam"] != ca.LAM or "error" in r:
                continue
            if r["solver"] == "alns":
                alns[r["instance"]] = r["total"]
            elif r["solver"] == "highs" and r["seconds"] == 60.0:
                highs[r["instance"]] = r["total"]
    return alns, highs


def results(city, pool):
    """{solver: {instance: total}} for one city and pool; AE falls back to the earlier alpha = 2 runs."""
    alphas = selected(city)
    out = {}
    for solver in ("ae", "sqbm", "sa"):
        alpha = alphas.get("ae" if solver == "ae" else "sqbm", ca.ALPHA if solver == "ae" else None)
        rows = [r for r in good(OUT / city / f"{pool}.jsonl") if r["selector"] == solver and r["alpha"] == alpha]
        if solver == "ae" and not rows and alpha == ca.ALPHA and legacy_ae(city, pool):
            rows = [r for r in good(legacy_ae(city, pool)) if r["alpha"] == alpha and r["size"] == ca.SIZE]
        out[solver] = {r["instance"]: r["total"] for r in rows}
    return out


def report(args):
    from scipy.stats import wilcoxon
    table = []
    for pool in POOLS:
        print(f"\n########## {pool} pool: % above ALNS (10 s, no pool), mean over 8 instances; [wins over ALNS]; N = 70, lam = {ca.LAM:g}")
        print(f"{'city':<9}" + "".join(f"{SOLVER_NAMES[s]:>22}" for s in ("ae", "sqbm", "sa")) + f"{'HiGHS 60 s (full)':>22}")
        gaps = {s: {} for s in ("ae", "sqbm", "sa", "highs")}
        for city in args.city:
            alns, highs = baselines(city)
            res = results(city, pool)
            res["highs"] = {i: v for i, v in highs.items()} if pool == "full" else {}
            cells = []
            for s in ("ae", "sqbm", "sa", "highs"):
                g = {i: 100 * (v / alns[i] - 1) for i, v in res[s].items() if i in alns}
                gaps[s].update({(city, i): v for i, v in g.items()})
                wins = sum(v < 0 for v in g.values())
                cells.append("-" if not g else f"{np.mean(list(g.values())):.1f} [{wins}] n={len(g)}")
                table.append({"pool": pool, "city": city, "solver": s, "n": len(g),
                              "mean_pct_above_alns": None if not g else round(float(np.mean(list(g.values()))), 2), "wins_over_alns": wins})
            print(f"{city:<9}" + "".join(f"{c:>22}" for c in cells))
        print(f"{'all':<9}" + "".join(f"{(lambda g: '-' if not g else '%.1f [%.1f, %.1f]' % boot(list(g.values())))(gaps[s]):>22}" for s in ("ae", "sqbm", "sa", "highs")))
        tests = []
        for a, b in (("ae", "sqbm"), ("ae", "sa"), ("sqbm", "sa")):
            common = sorted(set(gaps[a]) & set(gaps[b]))
            if len(common) >= 6:
                d = np.array([gaps[a][k] - gaps[b][k] for k in common])
                p = 1.0 if np.all(d == 0) else float(wilcoxon(d).pvalue)
                m, lo, hi = boot(d)
                tests.append([a, b, len(d), m, lo, hi, int((d < 0).sum()), int((d == 0).sum()), int((d > 0).sum()), p])
        if tests:
            adjusted = holm([t[-1] for t in tests])
            print("paired differences, percentage points (first minus second; negative = first better), instances of all cities pooled:")
            for t, ph in zip(tests, adjusted):
                print(f"  {SOLVER_NAMES[t[0]]} - {SOLVER_NAMES[t[1]]}: n={t[2]}  {t[3]:+.1f} [{t[4]:+.1f}, {t[5]:+.1f}]  better/equal/worse {t[6]}/{t[7]}/{t[8]}  p {t[9]:.3f}  Holm {ph:.3f}")
    out = ca.RESULTS / "selectors"
    out.mkdir(parents=True, exist_ok=True)
    import csv
    with (out / "selectors_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print("\ntable:", out / "selectors_summary.csv")


def main():
    global ARGS
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["check", "tune", "select", "test", "report"])
    p.add_argument("--city", nargs="+", default=list(CITIES))
    p.add_argument("--solvers", nargs="+", default=None, choices=["ae", "sqbm", "sa"])
    p.add_argument("--pools", nargs="+", default=list(POOLS), choices=list(POOLS))
    p.add_argument("--keys", default=str(ROOT.parent / "secret_keys" / "fixstartsamplify"))
    ARGS = p.parse_args()
    if ARGS.step == "tune":
        ARGS.solvers = ARGS.solvers or ["ae", "sqbm"]
    elif ARGS.step == "test":
        ARGS.solvers = ARGS.solvers or ["sqbm"]
    {"check": check, "tune": tune, "select": select, "test": test, "report": report}[ARGS.step](ARGS)


if __name__ == "__main__":
    main()
