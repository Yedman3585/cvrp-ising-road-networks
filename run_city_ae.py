#!/usr/bin/env python3
"""Amplify AE on route selection in another city: the lam = 8 gate test of run_lambda8.py, transferred.

    ~/qubo-env/bin/python run_city_ae.py check  --city newyork     # builds the pools offline, no cloud jobs
    ~/qubo-env/bin/python run_city_ae.py run    --city newyork     # 8 AE jobs, N = 70, lam = 8, instances 0-7, 10 s each
    ~/qubo-env/bin/python run_city_ae.py report --city newyork     # AE against ALNS (10 s) and HiGHS (60 s) from cities_2026-12-11

The constraint weight alpha = 2 is the one tuned on Almaty tuning instances (run_lambda8.py); it is NOT retuned for the new city,
so AE gets the same settings it had at home. Finished jobs are skipped on rerun. Results: experiments/cities_2026-12-11/ae/<city>/cloud.jsonl.
Every AE job is one cloud call of about 10 s of solver time (about 20 s of response time).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import run_selection as rs

ROOT = rs.ROOT
RESULTS = ROOT / "experiments/cities_2026-12-11"
LAM, SECONDS, ALPHA, SIZE = 8.0, 10.0, 2.0, 70


def city_paths(city):
    """(instance folder, graph file); same rule as run_classics.city_paths, repeated so this script needs no classics packages."""
    if city == "almaty":
        return ROOT / "data/instances/center4km_confirm", rs.rp.GRAPH
    if city.endswith("_small"):
        base = city[:-len("_small")]
        return ROOT / "data/instances" / f"{base}4km_small", ROOT / "city_graph_data" / f"{base}_center_4km.graphml"
    return ROOT / "data/instances" / f"{city}4km_confirm", ROOT / "city_graph_data" / f"{city}_center_4km.graphml"


def problems(city, instances):
    instdir, graphfile = city_paths(city)
    return list(rs.load_problems(instdir, [SIZE], instances, LAM, graphfile))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["check", "run", "report"])
    p.add_argument("--city", default="newyork")
    p.add_argument("--instances", type=int, nargs="+", default=list(range(8)))
    p.add_argument("--keys", default=str(ROOT.parent / "secret_keys" / "fixstartsamplify"))
    args = p.parse_args()
    out = RESULTS / "ae" / args.city
    path = out / "cloud.jsonl"
    if args.step == "check":
        for key, prob in problems(args.city, args.instances):
            prob.model(ALPHA)
            print(f"N={key[0]} #{key[1]}: {len(prob.columns)} route variables, K={prob.K}, start total {prob.total(prob.start):.3f} km")
    elif args.step == "run":
        from run_cloud_tests import load_keys
        out.mkdir(parents=True, exist_ok=True)
        print("keys found:", ", ".join(load_keys(Path(args.keys).expanduser())))
        rs.run_jobs(path, ((k, q, "ae", SECONDS, ALPHA) for k, q in problems(args.city, args.instances)), SimpleNamespace(sqbm_maxout=100))
    else:
        ae = {r["instance"]: r for r in rs.read(path) if "error" not in r}
        alns, highs = {}, {}
        for folder in (RESULTS / args.city, RESULTS / f"{args.city}_pool"):
            for r in rs.read(folder / "results.jsonl"):
                if r.get("total") is None or r["size"] != SIZE or r["lam"] != LAM or "error" in r:
                    continue
                if r["solver"] == "alns":
                    alns[r["instance"]] = r["total"]
                elif r["solver"] == "highs" and r["seconds"] == 60.0:
                    highs[r["instance"]] = r["total"]
        print(f"{args.city}, N={SIZE}, lam={LAM:g}: AE 10 s (alpha {ALPHA:g}) against ALNS 10 s and HiGHS 60 s on the pool")
        print("inst  columns   AE      ALNS    HiGHS60   AE vs ALNS %   AE vs HiGHS60 %")
        wins_alns = wins_highs = both = 0
        gaps = []
        for i in sorted(ae):
            a, n, h = ae[i]["total"], alns.get(i), highs.get(i)
            ga = (a / n - 1) * 100 if n else float("nan")
            gh = (a / h - 1) * 100 if h else float("nan")
            gaps.append(ga)
            wins_alns += bool(n and a < n)
            wins_highs += bool(h and a < h)
            both += bool(h)
            print(f"{i:>4}  {ae[i]['columns']:>7}  {a:7.2f}  {n if n else float('nan'):7.2f}  {h if h else float('nan'):8.2f}  {ga:11.1f}   {gh:13.1f}")
        if ae:
            print(f"AE better than ALNS on {wins_alns}/{len(ae)}; better than HiGHS60 on {wins_highs}/{both} (HiGHS found a solution there); "
                  f"mean AE vs ALNS {np.nanmean(gaps):+.1f}%")


if __name__ == "__main__":
    main()
