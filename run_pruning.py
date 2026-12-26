#!/usr/bin/env python3
"""Gate test without ML: does shrinking the route pool help Amplify AE? (N = 70, lam = 8)

    ~/qubo-env/bin/python run_pruning.py select   # offline: pick a pruning rule on confirm instances 16-23
    ~/qubo-env/bin/python run_pruning.py ae       # 8 AE jobs on instances 0-7 (full-pool AE results exist)
    ~/qubo-env/bin/python run_pruning.py report   # HiGHS and LNS on the same pruned pools, comparison

Criterion, fixed before any job on a pruned pool: pruning "helps AE" if the pruned-pool result
beats the full-pool AE result on at least 7 of the 8 instances. Pool size is fixed at 400.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import copy
import json
import time
from multiprocessing import Pool

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

import route_pool as rp
import run_lambda8 as l8
import run_selection as rs

OUT = l8.ROOT / "experiments/ising_pilot/pruning"
SIZE, LAM, DEV, TEST = 400, l8.LAM, list(range(16, 24)), l8.IDX
RULES = ("length", "crowding", "lp")


def lp_relaxation(p):
    """LP relaxation of the model in route_pool.select: (value, reduced cost) per route."""
    n, m, K = p.n, len(p.columns), p.K
    users: dict = {}
    for j, segs in enumerate(p.segs):
        for s in segs:
            users.setdefault(int(s), []).append(j)
    groups: dict = {}
    for s, js in users.items():
        if len(js) > 1:
            groups[tuple(js)] = groups.get(tuple(js), 0.0) + p.w[s]
    rows, cols, vals, rhs = [], [], [], []
    for g, (js, w) in enumerate(groups.items()):
        for k in range(1, min(K, len(js))):
            r = len(rhs)
            rows += [r] * (len(js) + 1)
            cols += [*js, m + g]
            vals += [w * LAM * k] * len(js) + [-1.0]
            rhs.append(w * LAM * k * (k + 1) / 2)
    total = m + len(groups)
    cuts = sparse.csr_matrix((vals, (rows, cols)), shape=(len(rhs), total))
    count = sparse.csr_matrix((np.ones(m), (np.zeros(m), np.arange(m))), shape=(1, total))
    cover = sparse.hstack([sparse.csr_matrix(p.M.T.astype(float)), sparse.csr_matrix((n, len(groups)))])
    res = linprog(np.r_[p.L, np.ones(len(groups))], A_ub=sparse.vstack([cuts, count]), b_ub=np.r_[rhs, K],
                  A_eq=cover, b_eq=np.ones(n), bounds=[(0, 1)] * m + [(0, None)] * len(groups), method="highs")
    assert res.status == 0, res.message
    return res.x[:m], res.lower.marginals[:m]


def scores(p, rule):
    size = p.M.sum(1)
    if rule == "length":
        return p.L / size
    if rule == "crowding":                      # length plus the penalty expected from other vehicles
        used = np.zeros(len(p.w))
        for segs in p.segs:
            used[segs] += 1
        expected = used * p.K / len(p.columns)
        return np.array([p.L[j] + LAM * float(p.w[s] @ expected[s]) for j, s in enumerate(p.segs)]) / size
    value, reduced = lp_relaxation(p)
    return reduced / size - 1000 * value


def restrict(p, rule):
    """Keep SIZE routes: the classical start (so a solution exists), then the best per customer, round-robin."""
    score = rule if isinstance(rule, np.ndarray) else scores(p, rule)
    ranked = [sorted(np.flatnonzero(p.M[:, c]), key=lambda j: score[j]) for c in range(p.n)]
    keep = dict.fromkeys(int(j) for j in p.start)
    rank = 0
    while len(keep) < SIZE and any(rank < len(r) for r in ranked):
        for r in ranked:
            if rank < len(r) and len(keep) < SIZE:
                keep.setdefault(int(r[rank]))
        rank += 1
    idx = list(keep)
    q = copy.copy(p)
    q.columns = [p.columns[j] for j in idx]
    q.segs = [p.segs[j] for j in idx]
    q.L, q.M, q.bits = p.L[idx], p.M[idx], [p.bits[j] for j in idx]
    q.start = list(range(len(p.start)))
    assert q.feasible(q.start)
    return q


def night_best(i):
    night = json.loads((l8.NIGHT / f"hard_70_{i}_{LAM}.json").read_text())
    names = ("lns_1", "lns_2", "lns_3", "lns_ref", "highs_short", "highs_long")
    return night, min(night[n] for n in names if night[n] is not None)


def dev_job(task):
    i, rule = task
    p = l8.problems(l8.CONFIRM, 70, [i])[0][1]
    t = time.perf_counter()
    q = restrict(p, rule)
    seconds = time.perf_counter() - t
    out = {"instance": i, "rule": rule, "prune_s": seconds}
    for name, limit in (("highs10", 10), ("highs60", 60)):
        chosen, _ = q.milp(limit)
        out[name] = None if chosen is None else q.total(chosen)
    return out


def select():
    path = OUT / "rule_selection.jsonl"
    done = {(r["instance"], r["rule"]) for r in rs.read(path)}
    with Pool(4) as pool:
        for r in pool.imap_unordered(dev_job, [(i, k) for i in DEV for k in RULES if (i, k) not in done]):
            rs.write(path, r)
            print(r, flush=True)
    rows = rs.read(path)
    table = {}
    for rule in RULES:
        mine = [r for r in rows if r["rule"] == rule]
        gap = {n: [100 * (r[n] / night_best(r["instance"])[1] - 1) for r in mine if r[n] is not None]
               for n in ("highs10", "highs60")}
        table[rule] = np.mean(gap["highs60"]) if len(gap["highs60"]) == len(mine) else np.inf
        print(f"{rule:9s} HiGHS60 on {SIZE} routes: gap {np.mean(gap['highs60']):.2f}% ({len(gap['highs60'])}/{len(mine)}) | "
              f"HiGHS10 gap {np.mean(gap['highs10']) if gap['highs10'] else float('nan'):.2f}% ({len(gap['highs10'])}/{len(mine)}) | "
              f"pruning takes {np.mean([r['prune_s'] for r in mine]):.1f} s")
    best = min(table, key=table.get)
    (OUT / "selected_rule.json").write_text(json.dumps({"rule": best}))
    print("selected rule:", best, "(gaps are to the best full-pool result of the night run)")


def size_job(task):
    global SIZE
    i, SIZE = task
    q = restrict(l8.problems(l8.CONFIRM, 70, [i])[0][1], "lp")
    out = {"instance": i, "size": SIZE}
    for name, limit in (("highs10", 10), ("highs60", 60)):
        chosen, bound = q.milp(limit)
        out[name] = None if chosen is None else q.total(chosen)
        out[name + "_bound"] = bound
    return out


def sizes():
    """Offline: how much quality the LP rule loses at different pool sizes (instances 16-23)."""
    path = OUT / "size_sweep.jsonl"
    done = {(r["instance"], r["size"]) for r in rs.read(path)}
    with Pool(4) as pool:
        todo = [(i, n) for n in (300, 400, 600, 800) for i in DEV if (i, n) not in done]
        for r in pool.imap_unordered(size_job, todo):
            rs.write(path, r)
    rows = rs.read(path)
    best = {i: min([night_best(i)[1]] + [r[k] for r in rows if r["instance"] == i
                   for k in ("highs10", "highs60") if r[k] is not None]) for i in DEV}

    def line(label, values10, values60, extra=""):
        text = f"{label:>5s}"
        for v in (values10, values60):
            gaps = [100 * (x / best[i] - 1) for i, x in zip(DEV, v) if x is not None]
            text += f"   solved {len(gaps)}/8 gap {np.mean(gaps) if gaps else float('nan'):6.2f}"
        print(text + extra)

    print("size   HiGHS 10 s                 HiGHS 60 s")
    for n in (300, 400, 600, 800):
        mine = sorted((r for r in rows if r["size"] == n), key=lambda r: r["instance"])
        proven = sum(r["highs60"] is not None and r["highs60"] - r["highs60_bound"] < 1e-3 * r["highs60"] for r in mine)
        line(str(n), [r["highs10"] for r in mine], [r["highs60"] for r in mine],
             f"   optimal on its pool: {proven}/8")
    night = [night_best(i)[0] for i in DEV]
    line("full", [r["highs_short"] for r in night], [r["highs_long"] for r in night])


def rule():
    return json.loads((OUT / "selected_rule.json").read_text())["rule"]


def ae():
    alpha = l8.selected_alpha()
    jobs = ((k, restrict(p, rule()), "ae", l8.SECONDS, alpha) for k, p in l8.problems(l8.CONFIRM, 70, TEST))
    print("keys found:", ", ".join(l8.load_keys(l8.ROOT.parent / "secret_keys" / "fixstartsamplify")))
    rs.run_jobs(OUT / "cloud.jsonl", jobs, l8.SimpleNamespace(sqbm_maxout=100))


def report():
    path = OUT / "classical.jsonl"
    done = {r["instance"] for r in rs.read(path)}
    for key, p in l8.problems(l8.CONFIRM, 70, TEST):
        if key[1] in done:
            continue
        q = restrict(p, rule())
        out = {"instance": key[1], "lns": [q.total(q.lns(l8.SECONDS, s)) for s in (1, 2, 3)]}
        for name, limit in (("highs10", 10), ("highs60", 60)):
            chosen, _ = q.milp(limit)
            out[name] = None if chosen is None else q.total(chosen)
        rs.write(path, out)
    cls = {r["instance"]: r for r in rs.read(path)}
    small = {r["instance"]: r for r in l8.good(OUT / "cloud.jsonl")}
    full = {r["instance"]: r for r in l8.good(l8.OUT / "cloud.jsonl")}
    lns_full = {r["instance"]: r["lns"] for r in rs.read(l8.OUT / "lns_idle.jsonl")}
    header = ("AE full", "AE small", "LNS full", "LNS small", "HiGHS10 small", "HiGHS60 small", "HiGHS60 full")
    print("\n  # " + "".join(f"{h:>15s}" for h in header))
    rows, wins = [], 0
    for i in TEST:
        night, best = night_best(i)
        values = (full[i]["total"], small[i]["total"], np.mean(lns_full[i]), np.mean(cls[i]["lns"]),
                  cls[i]["highs10"], cls[i]["highs60"], night["highs_long"])
        best = min([best, *(v for v in values if v is not None), *cls[i]["lns"], *lns_full[i]])
        gaps = [np.nan if v is None else 100 * (v / best - 1) for v in values]
        rows.append(gaps)
        wins += small[i]["total"] < full[i]["total"]
        print(f"  {i} " + "".join(f"{g:15.2f}" for g in gaps))
    print("mean" + "".join(f"{g:15.2f}" for g in np.nanmean(rows, axis=0)))
    print("solved" + "".join(f"{int(c):15d}" for c in np.sum(~np.isnan(rows), axis=0)))
    print(f"AE better on the pruned pool on {wins} of {len(TEST)}; criterion (7 of 8): {'PASS' if wins >= 7 else 'FAIL'}")
    print("raw-feasible AE jobs:", sum(r["best_was_raw"] for r in small.values()), "of", len(small))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["select", "sizes", "ae", "report"])
    step = p.parse_args().step
    OUT.mkdir(parents=True, exist_ok=True)
    {"select": select, "sizes": sizes, "ae": ae, "report": report}[step]()


if __name__ == "__main__":
    main()
