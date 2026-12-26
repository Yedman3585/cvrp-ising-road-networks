#!/usr/bin/env python3
"""Size sweep of the coupled objective: from which N on does AE stop matching the classical methods? (New York, N = 10..40)

    # classical side (cloud or any machine with the classics packages), results in experiments/cities_2026-12-11/sweep/<city>_small/:
    python3 run_classics.py run --city newyork_small --solvers alns --sizes 10 20 30 40 --lams 2 8 --seconds 10 --instances 0-5 --out OUT
    python3 run_classics.py run --city newyork_small --solvers highs --sizes 10 20 30 40 --lams 2 8 --seconds 60 --instances 0-5 --out OUT
    # AE (Mac, 6 instances x 4 sizes x 2 lam = 48 cloud jobs, 10 s each):
    ~/qubo-env/bin/python run_size_sweep.py ae     --city newyork_small
    ~/qubo-env/bin/python run_size_sweep.py report --city newyork_small

AE gets the full route pool of the instance, alpha = 2 (tuned on Almaty, not retuned). A separate file per lam, because run_selection
keys its jobs without lam. The report gives % above the best value found by any of the three methods on that instance.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import run_city_ae as ca
import run_selection as rs

SWEEP = ca.RESULTS / "sweep"


def path_for(city, lam):
    return SWEEP / city / f"ae_lam{lam:g}.jsonl"


def problems(city, size, lam, instances):
    """Problems of one size; an instance whose pool has no feasible start (savings with at most K routes) is skipped and reported."""
    instdir, graphfile = ca.city_paths(city)
    out = []
    for i in instances:
        try:
            out += list(rs.load_problems(instdir, [size], [i], lam, graphfile))
        except ValueError as exc:
            print(f"N={size} #{i} lam={lam:g}: skipped, no feasible start in the pool ({exc})", flush=True)
    return out


def ae(city, sizes, lams, instances, keys):
    from run_cloud_tests import load_keys
    print("keys found:", ", ".join(load_keys(Path(keys).expanduser())))
    for lam in lams:
        path = path_for(city, lam)
        path.parent.mkdir(parents=True, exist_ok=True)
        for size in sizes:
            rs.run_jobs(path, ((k, q, "ae", ca.SECONDS, ca.ALPHA) for k, q in problems(city, size, lam, instances)),
                        SimpleNamespace(sqbm_maxout=100))


def report(city, sizes, lams, instances):
    cls = [r for r in rs.read(SWEEP / city / "results.jsonl") if r.get("total") is not None and "error" not in r]
    print(f"{city}: mean % above the best of ALNS 10 s, HiGHS 60 s on the full pool, AE 10 s (alpha {ca.ALPHA:g}); per-instance best known")
    print(f"{'lam':>4} {'N':>3} {'inst':>4} {'columns':>8} {'ALNS':>7} {'HiGHS':>7} {'AE':>7}   {'ALNS=best':>9} {'HiGHS=best':>10} {'AE=best':>8}  {'HiGHS proved':>12}")
    for lam in lams:
        ae_rows = {(r["size"], r["instance"]): r for r in rs.read(path_for(city, lam)) if "error" not in r}
        for size in sizes:
            vals = {"alns": {}, "highs": {}, "ae": {}}
            status, cols = {}, []
            for r in cls:
                if r["size"] == size and r["lam"] == lam and r["instance"] in instances:
                    if r["solver"] == "alns":
                        vals["alns"][r["instance"]] = r["total"]
                    elif r["solver"] == "highs" and r["seconds"] == 60.0:
                        vals["highs"][r["instance"]] = r["total"]
                        status[r["instance"]] = "OPTIMAL" if r.get("wall_s", 99) < r["seconds"] - 2 else ""
                        cols.append(r.get("columns", 0))
            for i in instances:
                if (size, i) in ae_rows:
                    vals["ae"][i] = ae_rows[(size, i)]["total"]
                    cols.append(ae_rows[(size, i)].get("columns", 0))
            ids = [i for i in instances if all(i in vals[m] for m in vals)]
            if not ids:
                continue
            best = {i: min(vals[m][i] for m in vals) for i in ids}
            gap = {m: np.mean([100 * (vals[m][i] / best[i] - 1) for i in ids]) for m in vals}
            hit = {m: sum(vals[m][i] <= best[i] * 1.0005 for i in ids) for m in vals}
            proved = sum("OPTIMAL" == status.get(i, "") for i in ids)
            print(f"{lam:>4g} {size:>3} {len(ids):>4} {int(np.mean(cols)) if cols else 0:>8} {gap['alns']:7.2f} {gap['highs']:7.2f} {gap['ae']:7.2f}"
                  f"   {hit['alns']:>7}/{len(ids)} {hit['highs']:>8}/{len(ids)} {hit['ae']:>6}/{len(ids)}  {proved:>10}/{len(ids)}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["ae", "report"])
    p.add_argument("--city", default="newyork_small")
    p.add_argument("--sizes", type=int, nargs="+", default=[10, 20, 30, 40])
    p.add_argument("--lams", type=float, nargs="+", default=[2.0, 8.0])
    p.add_argument("--instances", type=int, nargs="+", default=list(range(6)))
    p.add_argument("--keys", default=str(ca.ROOT.parent / "secret_keys" / "fixstartsamplify"))
    a = p.parse_args()
    if a.step == "ae":
        ae(a.city, a.sizes, a.lams, a.instances, a.keys)
    else:
        report(a.city, a.sizes, a.lams, a.instances)


if __name__ == "__main__":
    main()
