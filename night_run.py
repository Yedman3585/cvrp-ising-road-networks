#!/usr/bin/env python3
"""Overnight offline run: no cloud jobs, no quota, no keys. Finished jobs are skipped on rerun.

    caffeinate -i -s python3 night_run.py        # the full night (about 4-5 hours on 4 workers)
    python3 night_run.py --smoke                 # two-minute self-test in a throwaway folder
    python3 night_run.py --summary               # rebuild the summary from finished jobs

Stage 1 (equal time): local descent from the logged AE / SQBM+ solutions against the same
descent from randomized Clarke-Wright and random starts, as anytime curves. The machine curve
starts at its 10 s solver limit (queue and network time are NOT counted, which favours it).

Stage 2 (hard regime, classical side only): fresh instances (24 per N, never used for tuning),
route selection with shared-street weight lam = 0.5, 2, 8: LNS 10 s x 3 seeds, HiGHS 10 s and
60 s, and a 300 s LNS as the reference. AE can be run on the same instances later.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import subprocess
import sys
import tempfile
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import route_pool as rp

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "experiments/night_2026-12-08"
CONFIRM = ROOT / "data/instances/center4km_confirm"
CONFIRM_SEED = 31261208
LAMS = (0.5, 2.0, 8.0)
MACHINE_S = 10.0


# ------------------------------------------------------------------ local descent
def descend(e, sol):
    """First-improvement descent (or-opt, swap, 2-opt, 2-opt*), no perturbation."""
    D, q, Q, K = e["dist_matrix"], e["demands_list"], e["vehicle_capacity"], e["num_vehicles"]

    def length(r):
        return 0.0 if not r else D[0][r[0]] + sum(D[a][b] for a, b in zip(r, r[1:])) + D[r[-1]][0]

    def weight(r):
        return sum(q[c - 1] for c in r)

    R = [list(r) for r in sol if r]
    assert len(R) <= K
    R += [[] for _ in range(K - len(R))]

    def neighbours(i, j):
        a, b = R[i], R[j]
        if i == j:
            n = len(a)
            for s in range(n):
                for t in range(s + 2, n + 1):
                    yield (a[:s] + a[s:t][::-1] + a[t:],)
            for m in (1, 2, 3):
                for s in range(n - m + 1):
                    seg, rest = a[s:s + m], a[:s] + a[s + m:]
                    for p in range(len(rest) + 1):
                        if p != s:
                            yield (rest[:p] + seg + rest[p:],)
            for s in range(n):
                for t in range(s + 1, n):
                    c = a[:]
                    c[s], c[t] = c[t], c[s]
                    yield (c,)
            return
        for m in (1, 2, 3):
            for s in range(len(a) - m + 1):
                seg, rest = a[s:s + m], a[:s] + a[s + m:]
                for p in range(len(b) + 1):
                    yield rest, b[:p] + seg + b[p:]
        for ma in (1, 2):
            for mb in (1, 2):
                for s in range(len(a) - ma + 1):
                    for t in range(len(b) - mb + 1):
                        yield a[:s] + b[t:t + mb] + a[s + ma:], b[:t] + a[s:s + ma] + b[t + mb:]
        for s in range(len(a) + 1):
            for t in range(len(b) + 1):
                yield a[:s] + b[t:], b[:t] + a[s:]

    cost = [length(r) for r in R]
    improved = True
    while improved:
        improved = False
        for i in range(K):
            for j in range(K):
                for cand in neighbours(i, j):
                    idx = (i,) if i == j else (i, j)
                    new = [length(r) for r in cand]
                    if sum(new) < sum(cost[k] for k in idx) - 1e-6 and all(weight(r) <= Q for r in cand):
                        for k, r, c in zip(idx, cand, new):
                            R[k], cost[k] = r, c
                        improved = True
                        break
    assert sorted(c for r in R for c in r) == list(range(1, len(q) + 1))
    return sum(cost)


def random_start(e, rng):
    q, Q, K = e["demands_list"], e["vehicle_capacity"], e["num_vehicles"]
    while True:
        R = [[] for _ in range(K)]
        for c in rng.permutation(len(q)) + 1:
            fit = [r for r in R if sum(q[x - 1] for x in r) + q[c - 1] <= Q]
            if not fit:
                break
            fit[rng.integers(len(fit))].append(int(c))
        else:
            return R


# ------------------------------------------------------------------ stage 1
def equal_time(job):
    size, instance, source, budget = job
    entries, best, runs = rp.load(rp.LOGS, rp.INSTANCES)
    e = entries[size, instance]
    curve, value, t0 = [], np.inf, time.perf_counter()

    def note(length, offset):
        nonlocal value
        if length < value - 1e-6:
            value = length
            curve.append((offset + time.perf_counter() - t0, 100 * (length / best[size, instance] - 1)))

    if source in ("ae", "sqbm"):
        run = runs[10, source, size, instance]
        sols = sorted((s for s in run["solutions"] if s["repaired_routes"]), key=lambda s: s["repaired_m"])
        for s in sols:
            if time.perf_counter() - t0 > budget:
                break
            note(descend(e, s["repaired_routes"]), MACHINE_S)
    else:
        rng, k = np.random.default_rng(1000 * size + instance), 0
        while time.perf_counter() - t0 < budget:
            k += 1
            if source == "savings":
                start = rp.savings_solutions(e, 1, 5000 + k, max_stops=len(e["demands_list"]))[0]
                if len(start) > e["num_vehicles"]:
                    continue
            else:
                start = random_start(e, rng)
            note(descend(e, start), 0.0)
    return {"size": size, "instance": instance, "source": source, "curve": curve}


# ------------------------------------------------------------------ stage 2
_graph = None


def road_graph():
    global _graph
    if _graph is None:
        import networkx as nx
        graph, seglen = nx.DiGraph(), {}
        for u, v, d in nx.read_graphml(rp.GRAPH).edges(data=True):
            w = float(d["length"])
            if not graph.has_edge(u, v) or w < graph[u][v]["w"]:
                graph.add_edge(u, v, w=w)
            seg = frozenset((u, v))
            seglen[seg] = min(seglen.get(seg, np.inf), w)
        _graph = graph, seglen
    return _graph


def hard_regime(job):
    folder, size, instance, lam, short, reference, highs_long = job
    from run_selection import Problem
    entry = next(e for e in json.loads((folder / f"N{size}.json").read_text()) if e["instance_idx"] == instance)
    p = Problem(entry, *road_graph(), lam)
    out = {"size": size, "instance": instance, "lam": lam, "columns": len(p.columns)}

    def keep(name, chosen):
        if chosen is None:
            out[name] = None
            return
        assert p.feasible(chosen)
        out[name] = p.total(chosen)
        out[name + "_routes"] = [sorted(p.columns[j][0]) for j in chosen]

    for seed in (1, 2, 3):
        keep(f"lns_{seed}", p.lns(short, seed))
    keep("lns_ref", p.lns(reference, 99))
    for name, seconds in (("highs_short", short), ("highs_long", highs_long)):
        chosen, bound = p.milp(seconds)
        keep(name, chosen)
        out[name + "_bound"] = bound
    return out


# ------------------------------------------------------------------ runner
def name_of(stage, job):
    parts = job[:3] if stage == "equal" else job[1:4]
    return f"{stage}_" + "_".join(str(x) for x in parts) + ".json"


def safe(task):
    stage, job, out = task
    try:
        result = (equal_time if stage == "equal" else hard_regime)(job)
        tmp = out / (name_of(stage, job) + ".tmp")
        tmp.write_text(json.dumps(result))
        tmp.rename(out / name_of(stage, job))
        return f"done  {name_of(stage, job)}"
    except Exception:
        return f"FAIL  {name_of(stage, job)}\n{traceback.format_exc()}"


def run_stage(stage, jobs, out, workers):
    todo = [(stage, job, out) for job in jobs if not (out / name_of(stage, job)).is_file()]
    print(f"\n=== stage {stage}: {len(todo)} of {len(jobs)} jobs to do, {time.strftime('%H:%M')}", flush=True)
    with Pool(workers) as pool:
        for i, message in enumerate(pool.imap_unordered(safe, todo), 1):
            print(f"[{i}/{len(todo)} {time.strftime('%H:%M')}] {message}", flush=True)
    summary(out)


def make_instances(folder, count):
    if (folder / "manifest.json").is_file():
        return
    subprocess.run([sys.executable, "generate_scaling_data.py", "--graph", "almaty_graph_data/almaty_center_4km.graphml",
                    "--output-dir", str(folder), "--sizes", "50,70", "--instances-per-size", str(count),
                    "--seed", str(CONFIRM_SEED)], cwd=ROOT, check=True)


def summary(out):
    lines = []
    equal = [json.loads(f.read_text()) for f in out.glob("equal_*.json")]
    if equal:
        lines.append("Stage 1: mean gap to best known (%) after T seconds in total; '-' = not every instance has a solution yet")
        for size in sorted({r["size"] for r in equal}):
            for source in ("ae", "sqbm", "savings", "random"):
                rows = [r for r in equal if r["size"] == size and r["source"] == source]
                cells = []
                for T in (11, 15, 20, 30, 60):
                    at = [[g for t, g in r["curve"] if t <= T] for r in rows]
                    cells.append(f"T={T}: {np.mean([a[-1] for a in at]):5.2f}" if rows and all(at) else f"T={T}:     -")
                lines.append(f"  N={size} {source:8s} n={len(rows)}  " + "  ".join(cells))
    hard = [json.loads(f.read_text()) for f in out.glob("hard_*.json")]
    if hard:
        lines.append("\nStage 2: gap (%) to the best value any method found on the instance")
        for size in sorted({r["size"] for r in hard}):
            for lam in sorted({r["lam"] for r in hard}):
                rows = [r for r in hard if r["size"] == size and r["lam"] == lam]
                if not rows:
                    continue
                names = ("lns_1", "lns_2", "lns_3", "lns_ref", "highs_short", "highs_long")
                best = [min(r[n] for n in names if r[n] is not None) for r in rows]
                gap = {n: [100 * (r[n] / b - 1) for r, b in zip(rows, best) if r[n] is not None] for n in names}
                short = gap["lns_1"] + gap["lns_2"] + gap["lns_3"]
                text = f"  N={size} lam={lam:<4g} n={len(rows)}  LNS short {np.mean(short):.2f}  LNS ref {np.mean(gap['lns_ref']):.2f}"
                for n in ("highs_short", "highs_long"):
                    mean = f"{np.mean(gap[n]):.2f}" if gap[n] else "-"
                    text += f"  {n} solved {len(gap[n])}/{len(rows)} gap {mean}"
                lines.append(text)
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("summary:", out / "summary.txt", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--summary", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    if a.summary:
        summary(OUT)
        return
    if a.smoke:
        scratch = Path(tempfile.mkdtemp(prefix="night_smoke_"))
        out, folder = scratch / "out", scratch / "instances"
        count, budget, short, reference, highs_long = 2, 5.0, 1.0, 2.0, 2.0
        stage1 = [(70, 0, s, budget) for s in ("ae", "sqbm", "savings", "random")]
        stage2 = [(folder, n, 0, lam, short, reference, highs_long) for n in (50, 70) for lam in LAMS]
    else:
        out, folder = OUT, CONFIRM
        count = 24
        stage1 = [(n, i, s, 60.0) for n in rp.SIZES for i in range(8) for s in ("ae", "sqbm", "savings", "random")]
        stage2 = [(folder, n, i, lam, 10.0, 300.0, 60.0) for i in range(count) for n in (70, 50) for lam in LAMS]
    out.mkdir(parents=True, exist_ok=True)
    run_stage("equal", stage1, out, a.workers)
    make_instances(folder, count)
    run_stage("hard", stage2, out, a.workers)
    print("\nall finished", time.strftime("%H:%M"))


if __name__ == "__main__":
    main()
