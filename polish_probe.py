"""Exploratory probe (07.12.2026): local descent from logged AE / SQBM+ solutions against the same
descent from an equal NUMBER of savings and random starts. Offline. Superseded by night_run.py stage 1,
which compares at equal TIME."""
import sys, json, time
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from route_pool import load, savings_solutions, LOGS, INSTANCES

def descend(e, sol):
    """Plain first-improvement descent: relocate/or-opt, swap, 2-opt, 2-opt*. No perturbation."""
    D, q, Q, K = e["dist_matrix"], e["demands_list"], e["vehicle_capacity"], e["num_vehicles"]
    L = lambda r: 0.0 if not r else D[0][r[0]] + sum(D[a][b] for a, b in zip(r, r[1:])) + D[r[-1]][0]
    W = lambda r: sum(q[c-1] for c in r)
    R = [list(r) for r in sol if r]
    R += [[] for _ in range(K - len(R))]
    def neighbours(i, j):
        a, b = R[i], R[j]
        if i == j:
            n = len(a)
            for s in range(n):
                for t in range(s+2, n+1):
                    yield (a[:s] + a[s:t][::-1] + a[t:],)
            for m in (1, 2, 3):
                for s in range(n-m+1):
                    seg, rest = a[s:s+m], a[:s] + a[s+m:]
                    for p in range(len(rest)+1):
                        if p != s: yield (rest[:p] + seg + rest[p:],)
            for s in range(n):
                for t in range(s+1, n):
                    c = a[:]; c[s], c[t] = c[t], c[s]; yield (c,)
        else:
            for m in (1, 2, 3):
                for s in range(len(a)-m+1):
                    seg, rest = a[s:s+m], a[:s] + a[s+m:]
                    for p in range(len(b)+1):
                        yield rest, b[:p] + seg + b[p:]
            for ma in (1, 2):
                for mb in (1, 2):
                    for s in range(len(a)-ma+1):
                        for t in range(len(b)-mb+1):
                            yield a[:s] + b[t:t+mb] + a[s+ma:], b[:t] + a[s:s+ma] + b[t+mb:]
            for s in range(len(a)+1):
                for t in range(len(b)+1):
                    yield a[:s] + b[t:], b[:t] + a[s:]
    cost = [L(r) for r in R]
    improved = True
    while improved:
        improved = False
        for i in range(K):
            for j in range(K):
                for cand in neighbours(i, j):
                    idx = (i,) if i == j else (i, j)
                    new = [L(r) for r in cand]
                    if sum(new) < sum(cost[k] for k in idx) - 1e-6 and all(W(r) <= Q for r in cand):
                        for k, r, c in zip(idx, cand, new): R[k], cost[k] = r, c
                        improved = True
                        break
    assert sorted(c for r in R for c in r) == list(range(1, len(q)+1))
    return sum(cost)

def random_solutions(e, count, seed):
    q, Q, K = e["demands_list"], e["vehicle_capacity"], e["num_vehicles"]
    rng, out = np.random.default_rng(seed), []
    for _ in range(10000):
        if len(out) == count: break
        R = [[] for _ in range(K)]; ok = True
        for c in rng.permutation(len(q)) + 1:
            fit = [r for r in R if sum(q[x-1] for x in r) + q[c-1] <= Q]
            if not fit: ok = False; break
            fit[rng.integers(len(fit))].append(int(c))
        if ok: out.append(R)
    return out

entries, best, runs = load(LOGS, INSTANCES)
rows = []
for key, e in sorted(entries.items()):
    for sec in (10,):
        for solver in ("ae", "sqbm"):
            r = runs.get((sec, solver, *key))
            if not r: continue
            sols = [s for s in r["solutions"] if s["repaired_routes"]]
            sols.sort(key=lambda s: s["repaired_m"])
            m = len(sols)
            if not m: continue
            gap = lambda x: 100*(x/best[key]-1)
            rec = dict(N=key[0], i=key[1], solver=solver, starts=m, raw=gap(sols[0]["repaired_m"]))
            groups = {"mach": [s["repaired_routes"] for s in sols],
                      "sav": savings_solutions(e, m, 11),
                      "rnd": random_solutions(e, m, 12)}
            for name, g in groups.items():
                t = time.perf_counter()
                vals = [descend(e, s) for s in g]
                rec[name+"_ls_s"] = time.perf_counter()-t
                rec[name+"_1"] = gap(vals[0]); rec[name+"_all"] = gap(min(vals))
            rows.append(rec)
    print(key, flush=True)
import pandas as pd
d = pd.DataFrame(rows)
d.to_csv(ROOT / "experiments/summary/polish_probe.csv", index=False)
print(d.groupby(["solver","N"])[["starts","raw","mach_1","sav_1","rnd_1","mach_all","sav_all","rnd_all","mach_ls_s","sav_ls_s","rnd_ls_s"]].mean().round(2).T.to_string())
