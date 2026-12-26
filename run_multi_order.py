#!/usr/bin/env python3
"""N = 10: route pool with several visiting orders per customer subset. Does it close the gap to ALNS, and does AE keep up?

    python3 run_multi_order.py classical          # exact optimum of each pool by HiGHS (offline), k in 1, 2, 3, 5 (--all adds every order)
    ~/qubo-env/bin/python run_multi_order.py ae --k 5     # AE on the pool with k orders per subset (12 jobs, 10 s, alpha 2)
    ~/qubo-env/bin/python run_multi_order.py report

Pool: every customer subset that fits one vehicle; per subset the k shortest non-dominated orders (multi_order_pool.py);
k = all is every non-dominated order, i.e. the exact problem for these instances.
ALNS values: sweep/newyork_small/results.jsonl. One-order reference: sweep/newyork_small/exh_highs.jsonl.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import multi_order_pool as mo
import run_city_ae as ca
import run_selection as rs

CITY, SIZE, LAMS, IDS = "newyork_small", 10, (2.0, 8.0), list(range(6))
KS = (1, 2, 3, 5, None)
OUT = ca.RESULTS / "sweep" / CITY
label = lambda k: "all" if k is None else str(k)


def problems(lam, k):
    mo.install(k)
    instdir, graphfile = ca.city_paths(CITY)
    return list(rs.load_problems(instdir, [SIZE], IDS, lam, graphfile))


def classical(seconds=60, with_all=False):
    path = OUT / "multi_highs.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["instance"], r["lam"], r["k"]) for r in rs.read(path)}
    for k in KS if with_all else KS[:-1]:
        for lam in LAMS:
            for key, p in problems(lam, k):
                if (key[1], lam, label(k)) in done:
                    continue
                import time
                t = time.time()
                chosen, bound = p.milp(seconds)
                rs.write(path, {"instance": key[1], "lam": lam, "k": label(k), "columns": len(p.columns),
                                "total": None if chosen is None else p.total(chosen), "bound": bound,
                                "wall_s": time.time() - t})
                print(label(k), lam, key[1], len(p.columns), flush=True)


def ae(keys, k):
    from run_cloud_tests import load_keys
    print("keys found:", ", ".join(load_keys(Path(keys).expanduser())))
    for lam in LAMS:
        path = OUT / f"ae_multi{label(k)}_lam{lam:g}.jsonl"
        rs.run_jobs(path, ((key, q, "ae", ca.SECONDS, ca.ALPHA) for key, q in problems(lam, k)), SimpleNamespace(sqbm_maxout=100))


def report(k_ae=None):
    alns = {(r["instance"], r["lam"]): r["total"] for r in rs.read(OUT / "results.jsonl")
            if r["solver"] == "alns" and r["size"] == SIZE and r.get("total") is not None}
    exact = {(r["instance"], r["lam"], r["k"]): r for r in rs.read(OUT / "multi_highs.jsonl")}
    print("N=10: % above the best of (ALNS 10 s, HiGHS optimum of each pool) per instance")
    for lam in LAMS:
        print(f"lam={lam:g}  columns / % above best, per instance 0..5")
        rows = {"alns": []}
        for i in IDS:
            vals = {"alns": alns[i, lam]}
            for k in KS:
                r = exact.get((i, lam, label(k)))
                if r and r["total"] is not None:
                    vals[label(k)] = r["total"]
            best = min(vals.values())
            for m, v in vals.items():
                rows.setdefault(m, []).append(100 * (v / best - 1))
            cols = {label(k): exact[i, lam, label(k)]["columns"] for k in KS if (i, lam, label(k)) in exact}
            print(f"  inst {i}: columns {cols}")
        for m, v in rows.items():
            print(f"  {m:>5}: " + " ".join(f"{x:6.2f}" for x in v) + f"   mean {np.mean(v):6.2f}")
    if k_ae is not None or any(OUT.glob("ae_multi*_lam*.jsonl")):
        for path in sorted(OUT.glob("ae_multi*_lam*.jsonl")):
            got = [r for r in rs.read(path) if "error" not in r]
            kk = path.name.split("_")[1][len("multi"):]
            lam = float(path.stem.split("lam")[1])
            diffs = []
            for r in got:
                ref = exact.get((r["instance"], lam, kk))
                if ref and ref["total"] is not None:
                    diffs.append(100 * (r["total"] / ref["total"] - 1))
            print(f"{path.name}: AE vs HiGHS optimum of the same pool, % (n={len(diffs)}): "
                  + " ".join(f"{x:.2f}" for x in diffs))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["classical", "ae", "report"])
    p.add_argument("--k", type=lambda s: None if s == "all" else int(s), default=5)
    p.add_argument("--seconds", type=float, default=120)
    p.add_argument("--all", action="store_true", help="also solve the pool of every non-dominated order (8.6k+ columns; heavy, ran out of memory in the cloud from instance 1)")
    p.add_argument("--keys", default=str(ca.ROOT.parent / "secret_keys" / "fixstartsamplify"))
    a = p.parse_args()
    {"classical": lambda: classical(a.seconds, a.all), "ae": lambda: ae(a.keys, a.k), "report": report}[a.step]()
