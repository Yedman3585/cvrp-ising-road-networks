#!/usr/bin/env python3
"""N = 20, 30: does a route pool with several orders per subset (subsets from the ordinary pool) approach ALNS?

    python3 run_multi_scale.py classical   # HiGHS optimum (120 s) of the pool with k = 1, 3, 5 orders per subset, offline
    python3 run_multi_scale.py report
Reference ALNS: sweep/newyork_small/results.jsonl.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

import multi_order_pool as mo
import run_city_ae as ca
import run_selection as rs

CITY, SIZES, LAMS, IDS, KS = "newyork_small", (20, 30), (2.0, 8.0), list(range(6)), (1, 3, 5)
OUT = ca.RESULTS / "sweep" / CITY


def problems(size, lam, k):
    import json
    mo.install_pooled(k)
    instdir, graphfile = ca.city_paths(CITY)
    for entry_idx in IDS:
        try:
            yield next_one(instdir, graphfile, size, entry_idx, lam)
        except Exception as e:                       # no savings start with <= K routes
            print("skipped", size, entry_idx, type(e).__name__, flush=True)


def next_one(instdir, graphfile, size, idx, lam):
    return next(iter(rs.load_problems(instdir, [size], [idx], lam, graphfile)))


def classical(seconds):
    path = OUT / "multi_scale_highs.jsonl"
    done = {(r["size"], r["instance"], r["lam"], r["k"]) for r in rs.read(path)}
    for size in SIZES:
        for k in KS:
            for lam in LAMS:
                for key, p in problems(size, lam, k):
                    if (size, key[1], lam, k) in done:
                        continue
                    t = time.time()
                    chosen, bound = p.milp(seconds)
                    wall = time.time() - t
                    rs.write(path, {"size": size, "instance": key[1], "lam": lam, "k": k, "columns": len(p.columns),
                                    "total": None if chosen is None else p.total(chosen), "bound": bound, "wall_s": wall})
                    print(size, k, lam, key[1], len(p.columns), round(wall, 1), flush=True)


def report():
    alns = {(r["size"], r["instance"], r["lam"]): r["total"] for r in rs.read(OUT / "results.jsonl")
            if r["solver"] == "alns" and r.get("total") is not None}
    rows = rs.read(OUT / "multi_scale_highs.jsonl")
    for size in SIZES:
        for lam in LAMS:
            print(f"N={size} lam={lam:g}: % above ALNS 10 s (HiGHS optimum of the pool; * = not proved in the limit), columns")
            gaps = {k: [] for k in KS}
            for i in IDS:
                cells = []
                for k in KS:
                    r = next((x for x in rows if (x["size"], x["instance"], x["lam"], x["k"]) == (size, i, lam, k)), None)
                    a = alns.get((size, i, lam))
                    if r is None or a is None:
                        cells.append("   -   ")
                        continue
                    if r["total"] is None:
                        cells.append(f"none({r['columns']})")
                        continue
                    g = 100 * (r["total"] / a - 1)
                    gaps[k].append(g)
                    cells.append(f"{g:6.2f}{'*' if r['wall_s'] > 117 else ' '}({r['columns']})")
                print(f"  inst {i}: " + "  ".join(cells))
            print("  mean:   " + "  ".join(f"k={k}: {np.mean(v):.2f} (n={len(v)})" for k, v in gaps.items() if v))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["classical", "report"])
    p.add_argument("--seconds", type=float, default=120)
    a = p.parse_args()
    {"classical": lambda: classical(a.seconds), "report": report}[a.step]()
