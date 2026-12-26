#!/usr/bin/env python3
"""Gate test: Amplify AE on route selection with shared-street weight lam = 8, N = 70.

    ~/qubo-env/bin/python run_lambda8.py tune     # 6 AE jobs: constraint weight on tuning instances (N=50)
    ~/qubo-env/bin/python run_lambda8.py test     # 8 AE jobs: confirm instances 0-7, 10 s
    ~/qubo-env/bin/python run_lambda8.py report   # reruns LNS 10 s x 3 seeds (idle machine) and compares

Criterion, fixed before any AE job at lam = 8: AE passes if its selection beats the mean of
the three 10 s LNS runs on at least 7 of the 8 instances. Otherwise this branch is closed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import route_pool as rp
import run_selection as rs
from run_cloud_tests import load_keys

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "experiments/ising_pilot/selection_lam8"
CONFIRM = ROOT / "data/instances/center4km_confirm"
NIGHT = ROOT / "experiments/night_2026-12-08"
LAM, SECONDS = 8.0, 10.0
ALPHAS = (2.0, 8.0, 32.0)          # 2 was selected at lam = 0.5
IDX = list(range(8))


def problems(folder, size, instances):
    return list(rs.load_problems(folder, [size], instances, LAM, rp.GRAPH))


def good(path):
    return [r for r in rs.read(path) if "error" not in r]


def selected_alpha():
    rows = good(OUT / "tuning.jsonl")
    best = {i: min(r["total"] for r in rows if r["instance"] == i) for i in {r["instance"] for r in rows}}
    table = []
    for a in ALPHAS:
        mine = [r for r in rows if r["alpha"] == a]
        if len(mine) < len(best):
            raise SystemExit("tuning incomplete; rerun 'tune'")
        table.append((-sum(r["best_was_raw"] for r in mine), np.mean([r["total"] / best[r["instance"]] for r in mine]), a))
        print(f"alpha {a:>4g}: raw-feasible best on {-table[-1][0]}/{len(mine)}, relative objective {table[-1][1]:.4f}")
    return min(table)[2]


def send(path, jobs):
    OUT.mkdir(parents=True, exist_ok=True)
    print("keys found:", ", ".join(load_keys(ROOT.parent / "secret_keys" / "fixstartsamplify")))
    rs.run_jobs(path, jobs, SimpleNamespace(sqbm_maxout=100))


def report():
    path = OUT / "lns_idle.jsonl"
    done = {r["instance"] for r in rs.read(path)}
    for key, p in problems(CONFIRM, 70, IDX):
        if key[1] not in done:
            rs.write(path, {"instance": key[1], "lns": [p.total(p.lns(SECONDS, s)) for s in (1, 2, 3)]})
    lns = {r["instance"]: r["lns"] for r in rs.read(path)}
    ae = {r["instance"]: r for r in good(OUT / "cloud.jsonl")}
    names = ("lns_1", "lns_2", "lns_3", "lns_ref", "highs_short", "highs_long")
    wins, rows = 0, []
    print("\n  #     AE    LNS10  LNS300  HiGHS60   (gap %, to the best of all)   AE raw / moved / response s")
    for i in IDX:
        if i not in ae:
            print(f"  {i}  no AE result")
            continue
        night = json.loads((NIGHT / f"hard_70_{i}_{LAM}.json").read_text())
        best = min([ae[i]["total"], *lns[i], *(night[n] for n in names if night[n] is not None)])
        gap = lambda v: 100 * (v / best - 1)
        row = (gap(ae[i]["total"]), gap(np.mean(lns[i])), gap(night["lns_ref"]), gap(night["highs_long"]))
        rows.append(row)
        wins += ae[i]["total"] < np.mean(lns[i])
        print(f"  {i}  " + "  ".join(f"{v:6.2f}" for v in row)
              + f"      {ae[i]['best_was_raw']} / {ae[i]['customers_moved']} / {ae[i]['response_s']:.0f}")
    if rows:
        print("mean " + "  ".join(f"{v:6.2f}" for v in np.mean(rows, axis=0)))
        print(f"AE better than LNS 10 s on {wins} of {len(rows)}; criterion (7 of 8): {'PASS' if wins >= 7 else 'FAIL'}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["tune", "test", "report"])
    step = p.parse_args().step
    if step == "tune":
        tuning = problems(ROOT / "data/instances/center4km_tuning", 50, [0, 1])
        send(OUT / "tuning.jsonl", ((k, q, "ae", SECONDS, a) for a in ALPHAS for k, q in tuning))
        print("selected alpha:", selected_alpha())
    elif step == "test":
        alpha = selected_alpha()
        print("selected alpha:", alpha)
        send(OUT / "cloud.jsonl", ((k, q, "ae", SECONDS, alpha) for k, q in problems(CONFIRM, 70, IDX)))
    else:
        report()


if __name__ == "__main__":
    main()
