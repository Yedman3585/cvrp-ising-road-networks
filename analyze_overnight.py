#!/usr/bin/env python3
"""Summarise experiments/overnight_ae_gnn/*.jsonl (no scipy needed).

  python analyze_overnight.py [DIR]

Phase 1: does the penalty weight matter in AE Qubo mode?
  - per (N, solver, weight, capacity_weight): feasibility and mean gap to OR-Tools
  - spread of the mean gap across weights (the "sensitivity")
  - paired comparison of every Qubo config with AE Constraint on the same
    instances: mean difference, bootstrap 95% CI, exact sign test
Phase 2: GNN vs fixed configs (same paired statistics, reference = new_best)
Phase 3: run-to-run spread of the same job repeated
Phase 4: N=30, AE Constraint vs Qubo
Gaps are 100*(best_repaired/ortools - 1); infeasible jobs are counted as failures,
not dropped, in the feasibility column and excluded from the paired gap tests.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np

DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "experiments" / "overnight_ae_gnn"
RNG = np.random.default_rng(0)


def load(name):
    f = DIR / name
    if not f.exists():
        return [], 0
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    ok = [r for r in rows if "error" not in r]
    return ok, len(rows) - len(ok)


def gap(r):
    if r.get("best_repaired_m") is None or not r.get("ortools_m"):
        return None
    return 100.0 * (r["best_repaired_m"] / r["ortools_m"] - 1.0)


def sign_test_p(wins, losses):
    n = wins + losses
    if n == 0:
        return float("nan")
    k = min(wins, losses)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired(a_by_inst, b_by_inst):
    """a, b: {(size, instance): gap}. Returns (n, mean(a-b), ci_lo, ci_hi, a_better, b_better, p)."""
    keys = [k for k in a_by_inst if k in b_by_inst and a_by_inst[k] is not None and b_by_inst[k] is not None]
    if not keys:
        return None
    d = np.array([a_by_inst[k] - b_by_inst[k] for k in keys])
    boots = [RNG.choice(d, len(d)).mean() for _ in range(2000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    wins, losses = int((d < -1e-9).sum()), int((d > 1e-9).sum())
    return len(d), d.mean(), lo, hi, wins, losses, sign_test_p(wins, losses)


def fmt_pair(label, res):
    if res is None:
        return f"  {label:<34} no common instances"
    n, m, lo, hi, w, l, p = res
    return (f"  {label:<34} n={n:<3} mean diff {m:+6.2f} pp  95% CI [{lo:+6.2f}, {hi:+6.2f}]  "
            f"better/worse {w}/{l}  sign-test p={p:.3f}")


def table(ok, key_fn, title):
    groups = defaultdict(list)
    for r in ok:
        groups[key_fn(r)].append(r)
    print(f"\n{title}")
    print(f"  {'config':<34}{'jobs':>5}{'feasible':>10}{'raw-feas':>9}{'mean gap %':>12}{'best-of-solutions':>19}")
    out = {}
    for k, v in sorted(groups.items(), key=lambda kv: str(kv[0])):
        gs = [g for g in map(gap, v) if g is not None]
        feas = sum(1 for r in v if r.get("best_repaired_m") is not None)
        raw = sum(1 for r in v if r.get("best_raw_m") is not None)
        nsol = np.mean([len(r.get("solutions", [])) for r in v]) if v and "solutions" in v[0] else float("nan")
        mg = float(np.mean(gs)) if gs else float("nan")
        print(f"  {str(k):<34}{len(v):>5}{feas:>6}/{len(v):<3}{raw:>5}/{len(v):<3}{mg:>12.2f}{nsol:>19.1f}")
        out[k] = {(r["size"], r["instance"]): gap(r) for r in v}
    return out


def phase1():
    ok, err = load("phase1_weight_sensitivity.jsonl")
    print(f"\n=== PHASE 1: weight sensitivity   ({len(ok)} ok, {err} errors)")
    if not ok:
        return
    for size in sorted({r["size"] for r in ok}):
        sub = [r for r in ok if r["size"] == size]
        by = table(sub, lambda r: (r["solver"], r["weight"], r["capacity_weight"]), f"N={size}")
        means = {k: np.nanmean([g for g in v.values() if g is not None])
                 for k, v in by.items() if any(g is not None for g in v.values())}
        qubo = {k: m for k, m in means.items() if k[0] == "ae-qubo"}
        if qubo:
            print(f"  -> Qubo mean gap ranges {min(qubo.values()):.2f}% .. {max(qubo.values()):.2f}% "
                  f"over {len(qubo)} weight settings (spread {max(qubo.values()) - min(qubo.values()):.2f} pp)")
        ref = by.get(("ae-constraint", None, None))
        if ref:
            print("  paired vs AE Constraint (negative = Qubo config is better):")
            for k, v in sorted(by.items(), key=lambda kv: str(kv[0])):
                if k[0] == "ae-qubo":
                    print(fmt_pair(f"w={k[1]} cw={k[2]}", paired(v, ref)))


def phase2():
    ok, err = load("phase2_gnn_vs_fixed.jsonl")
    print(f"\n=== PHASE 2: GNN vs fixed configs   ({len(ok)} ok, {err} errors)")
    if not ok:
        print("  (no data: phase 2 needs torch + torch_geometric in qubo-env)")
        return
    by = table(ok, lambda r: (r["size"], r["solver"].replace("gnn-qubo-", "")), "by size and config")
    for size in sorted({k[0] for k in by}):
        ref = by.get((size, "new_best"))
        gnn = by.get((size, "gnn_rl"))
        if ref and gnn:
            print(fmt_pair(f"N={size}: gnn_rl vs new_best", paired(gnn, ref)))
        agg = by.get((size, "aggressive"))
        if agg and gnn:
            print(fmt_pair(f"N={size}: gnn_rl vs aggressive", paired(gnn, agg)))


def phase3():
    ok, err = load("phase3_repeats.jsonl")
    print(f"\n=== PHASE 3: repeat variance   ({len(ok)} ok, {err} errors)")
    groups = defaultdict(list)
    for r in ok:
        if r.get("best_repaired_m") is not None:
            groups[(r["size"], r["instance"])].append(r["best_repaired_m"])
    spreads = []
    for k, v in sorted(groups.items()):
        if len(v) >= 2:
            s = 100 * (max(v) - min(v)) / min(v)
            spreads.append(s)
            print(f"  N={k[0]} #{k[1]}: {len(v)} runs  min {min(v):.0f}  max {max(v):.0f}  spread {s:.2f}%  "
                  f"distinct values {len(set(round(x) for x in v))}")
    if spreads:
        print(f"  mean spread {np.mean(spreads):.2f}%, max {max(spreads):.2f}%")


def phase4():
    ok, err = load("phase4_scale.jsonl")
    print(f"\n=== PHASE 4: N=30   ({len(ok)} ok, {err} errors)")
    if not ok:
        return
    by = table(ok, lambda r: (r["solver"], r["sent_variables"]), "N=30")
    print("  (gap is None when OR-Tools reference was not recorded in this phase)")
    for r in sorted(ok, key=lambda r: (r["instance"], r["solver"])):
        print(f"  #{r['instance']} {r['solver']:<14} repaired={r.get('best_repaired_m')} raw={r.get('best_raw_m')}")


if __name__ == "__main__":
    print(f"reading {DIR}")
    phase1()
    phase2()
    phase3()
    phase4()
