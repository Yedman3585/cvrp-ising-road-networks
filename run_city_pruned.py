#!/usr/bin/env python3
"""Does the LP pool pruning of run_pruning.py help AE in another city, and where does the gap to ALNS come from? (N = 70, lam = 8)

    ~/qubo-env/bin/python run_city_pruned.py classical --city newyork   # offline: HiGHS 10 s and 60 s on the pruned pool
    ~/qubo-env/bin/python run_city_pruned.py ae        --city newyork   # 8 AE jobs on the pruned pool (cloud quota)
    ~/qubo-env/bin/python run_city_pruned.py report    --city newyork   # decomposition table

Pruning is exactly run_pruning.restrict(p, "lp") with 400 routes (the rule chosen on Almaty, not retuned). Alpha = 2 as in run_city_ae.py.
Results: experiments/cities_2026-12-11/ae/<city>_pruned/{classical,cloud}.jsonl; the report also reads ae/<city>/cloud.jsonl (full pool AE)
and <city>/results.jsonl, <city>_pool/results.jsonl (ALNS, HiGHS 60 s on the full pool).
"""
from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import run_city_ae as ca
import run_pruning as pr
import run_selection as rs

OUT = ca.RESULTS / "ae"


def pruned(city, instances):
    for key, prob in ca.problems(city, instances):
        yield key, pr.restrict(prob, "lp")


def classical(city, instances):
    path = OUT / f"{city}_pruned" / "classical.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {r["instance"] for r in rs.read(path)}
    for key, q in pruned(city, instances):
        if key[1] in done:
            continue
        out = {"instance": key[1], "columns": len(q.columns), "start": q.total(q.start)}
        for name, limit in (("highs10", 10), ("highs60", 60)):
            chosen, _ = q.milp(limit)
            out[name] = None if chosen is None else q.total(chosen)
        rs.write(path, out)
        print(f"#{key[1]}: {out}", flush=True)


def ae(city, instances, keys):
    from run_cloud_tests import load_keys
    print("keys found:", ", ".join(load_keys(Path(keys).expanduser())))
    path = OUT / f"{city}_pruned" / "cloud.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    rs.run_jobs(path, ((k, q, "ae", ca.SECONDS, ca.ALPHA) for k, q in pruned(city, instances)), SimpleNamespace(sqbm_maxout=100))


def report(city):
    alns, highs = {}, {}
    for folder in (ca.RESULTS / city, ca.RESULTS / f"{city}_pool"):
        for r in rs.read(folder / "results.jsonl"):
            if r.get("total") is None or r["size"] != ca.SIZE or r["lam"] != ca.LAM or "error" in r:
                continue
            if r["solver"] == "alns":
                alns[r["instance"]] = r["total"]
            elif r["solver"] == "highs" and r["seconds"] == 60.0:
                highs[r["instance"]] = r["total"]
    full = {r["instance"]: r["total"] for r in rs.read(OUT / city / "cloud.jsonl") if "error" not in r}
    small = {r["instance"]: r for r in rs.read(OUT / f"{city}_pruned" / "cloud.jsonl") if "error" not in r}
    cls = {r["instance"]: r for r in rs.read(OUT / f"{city}_pruned" / "classical.jsonl")}
    print(f"{city}, N={ca.SIZE}, lam={ca.LAM:g}: % above ALNS (10 s, no pool); pruned pool = 400 routes by LP")
    cols = ("ALNS", "HiGHS60 full", "HiGHS10 pruned", "HiGHS60 pruned", "AE full", "AE pruned")
    print("inst" + "".join(f"{c:>16s}" for c in cols))
    rows = []
    for i in sorted(small):
        base = alns[i]
        vals = (base, highs.get(i), cls.get(i, {}).get("highs10"), cls.get(i, {}).get("highs60"), full.get(i), small[i]["total"])
        gaps = [np.nan if v is None else 100 * (v / base - 1) for v in vals]
        rows.append(gaps)
        print(f"{i:>4}" + "".join(f"{g:16.1f}" for g in gaps))
    rows = np.array(rows)
    print("mean" + "".join(f"{g:16.1f}" for g in np.nanmean(rows, axis=0)))
    print("found" + "".join(f"{int(c):16d}" for c in np.sum(~np.isnan(rows), axis=0)))
    wins = sum(small[i]["total"] < full[i] for i in small if i in full)
    print(f"AE pruned better than AE full on {wins} of {len(small)}; better than ALNS on {sum(small[i]['total'] < alns[i] for i in small)} of {len(small)}")
    both = [i for i in small if cls.get(i, {}).get("highs10") is not None]
    if both:
        print(f"AE pruned vs HiGHS10 pruned: better on {sum(small[i]['total'] < cls[i]['highs10'] for i in both)} of {len(both)}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["classical", "ae", "report"])
    p.add_argument("--city", default="newyork")
    p.add_argument("--instances", type=int, nargs="+", default=list(range(8)))
    p.add_argument("--keys", default=str(ca.ROOT.parent / "secret_keys" / "fixstartsamplify"))
    args = p.parse_args()
    if args.step == "classical":
        classical(args.city, args.instances)
    elif args.step == "ae":
        ae(args.city, args.instances, args.keys)
    else:
        report(args.city)


if __name__ == "__main__":
    main()
