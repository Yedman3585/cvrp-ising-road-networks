#!/usr/bin/env python3
"""N = 10 with the exhaustive route pool: is AE comparable to an exact solver once the pool no longer limits the answer?

    python3 run_exhaustive_ae.py classical   # exact optimum of the exhaustive pool by HiGHS (seconds), offline
    ~/qubo-env/bin/python run_exhaustive_ae.py ae      # 12 AE jobs (6 instances x lam 2, 8), 10 s each, alpha 2
    ~/qubo-env/bin/python run_exhaustive_ae.py report

Pool: every customer subset that fits one vehicle, shortest tour by Held-Karp (exhaustive_pool.py), 377-717 routes at N = 10.
The reference ALNS values come from sweep/newyork_small/results.jsonl (run_size_sweep.py).
"""
from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import exhaustive_pool
import run_city_ae as ca
import run_selection as rs

exhaustive_pool.install()
CITY, SIZE, LAMS, IDS = "newyork_small", 10, (2.0, 8.0), list(range(6))
OUT = ca.RESULTS / "sweep" / CITY


def problems(lam):
    instdir, graphfile = ca.city_paths(CITY)
    return list(rs.load_problems(instdir, [SIZE], IDS, lam, graphfile))


def classical():
    path = OUT / "exh_highs.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["instance"], r["lam"]) for r in rs.read(path)}
    for lam in LAMS:
        for key, p in problems(lam):
            if (key[1], lam) in done:
                continue
            chosen, _ = p.milp(60)
            rs.write(path, {"instance": key[1], "lam": lam, "columns": len(p.columns), "total": p.total(chosen)})


def ae(keys):
    from run_cloud_tests import load_keys
    print("keys found:", ", ".join(load_keys(Path(keys).expanduser())))
    for lam in LAMS:
        path = OUT / f"ae_exh_lam{lam:g}.jsonl"
        rs.run_jobs(path, ((k, q, "ae", ca.SECONDS, ca.ALPHA) for k, q in problems(lam)), SimpleNamespace(sqbm_maxout=100))


def report():
    alns = {(r["instance"], r["lam"]): r["total"] for r in rs.read(OUT / "results.jsonl")
            if r["solver"] == "alns" and r["size"] == SIZE and r.get("total") is not None}
    exact = {(r["instance"], r["lam"]): r["total"] for r in rs.read(OUT / "exh_highs.jsonl")}
    print("N=10, exhaustive pool: % above the best of (ALNS 10 s, HiGHS optimum of the pool, AE 10 s)")
    print(f"{'lam':>4} {'inst':>4} {'columns':>8} {'ALNS':>8} {'HiGHS':>8} {'AE':>8}")
    for lam in LAMS:
        got = {r["instance"]: r for r in rs.read(OUT / f"ae_exh_lam{lam:g}.jsonl") if "error" not in r}
        gaps = {"alns": [], "highs": [], "ae": []}
        for i in IDS:
            if i not in got:
                continue
            vals = {"alns": alns[i, lam], "highs": exact[i, lam], "ae": got[i]["total"]}
            best = min(vals.values())
            for m, v in vals.items():
                gaps[m].append(100 * (v / best - 1))
            print(f"{lam:>4g} {i:>4} {got[i]['columns']:>8} " + " ".join(f"{100 * (v / best - 1):8.2f}" for v in vals.values()))
        if gaps["ae"]:
            print(f"{lam:>4g} mean {'':>13}" + " ".join(f"{np.mean(gaps[m]):8.2f}" for m in ("alns", "highs", "ae")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["classical", "ae", "report"])
    p.add_argument("--keys", default=str(ca.ROOT.parent / "secret_keys" / "fixstartsamplify"))
    a = p.parse_args()
    {"classical": classical, "ae": lambda: ae(a.keys), "report": report}[a.step]()
