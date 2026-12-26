#!/usr/bin/env python3
"""Learned pruning of the route pool (N = 70, lam = 8). Offline, no cloud jobs. Resumable.

    ~/qubo-env/bin/python run_ml_pruning.py data    # 200 new training instances, labelled
    ~/qubo-env/bin/python run_ml_pruning.py train   # gradient boosting on route features
    ~/qubo-env/bin/python run_ml_pruning.py eval    # against LP pruning on instances 16-23

Criterion, fixed before training: with 400 routes, the model's pool must lose at most HALF of
what the LP-pruned pool loses (mean gap of HiGHS 60 s, instances 16-23). Instances 8-15 are
not touched here; they are kept for a final test.
"""
from __future__ import annotations

import argparse
import json
import pickle
import shutil
import subprocess
import sys
from multiprocessing import Pool

import numpy as np

import run_pruning as pr
import run_lambda8 as l8
import run_selection as rs

OUT = l8.ROOT / "experiments/ising_pilot/ml_pruning"
TRAIN = l8.ROOT / "data/instances/center4km_train"
SEED, COUNT = 41261208, 200
LAM = l8.LAM


def features(p):
    """One row per route, plus the LP score used by the baseline rule."""
    value, reduced = pr.lp_relaxation(p)
    m, size = len(p.columns), p.M.sum(1)
    unit = float(np.median(p.L / size))
    used, lp_load = np.zeros(len(p.w)), np.zeros(len(p.w))
    for j, segs in enumerate(p.segs):
        used[segs] += 1
        lp_load[segs] += value[j]
    expected = used * p.K / m
    crowd = np.array([LAM * float(p.w[s] @ expected[s]) for s in p.segs])
    popularity = np.array([float(p.w[s] @ expected[s]) / max(float(p.w[s].sum()), 1e-9) for s in p.segs])
    congestion = np.array([LAM * float(p.w[s] @ np.maximum(lp_load[s] - value[j], 0)) for j, s in enumerate(p.segs)])
    ranks = []
    for key in (reduced / size, p.L / size):
        table = np.full((m, p.n), np.nan)
        for c in range(p.n):
            has = np.flatnonzero(p.M[:, c])
            table[has[np.argsort(key[has])], c] = np.arange(len(has)) / len(has)
        ranks += [np.nanmin(table, 1), np.nanmean(table, 1)]
    cover = p.M.sum(0)
    demand = np.asarray(p.entry["demands_list"])
    start = np.zeros(m)
    start[list(p.start)] = 1
    X = np.column_stack([size, p.L / size / unit, p.L / unit, (p.L + crowd) / size / unit, popularity, value,
                         reduced / size / unit, *ranks, congestion / size / unit,
                         (p.L + congestion) / size / unit, p.M @ demand / p.entry["vehicle_capacity"], start,
                         np.array([cover[row].min() for row in p.M]) / m])
    return X.astype(np.float32), reduced / size - 1000 * value


def label(i):
    p = l8.problems(TRAIN, 70, [i])[0][1]
    X, lp_score = features(p)
    pr.SIZE = 800
    q = pr.restrict(p, lp_score)
    chosen, _ = q.milp(60)
    lookup = {s: j for j, (s, _, _) in enumerate(p.columns)}
    first = p.start if chosen is None else [lookup[q.columns[j][0]] for j in chosen]
    solutions = [first] + [p.lns(10, seed, start=first) for seed in (1, 2)]   # may use routes the LP cut
    best = min(p.total(s) for s in solutions)
    y = np.zeros(len(p.columns), np.int8)
    for s in solutions:
        if p.total(s) <= 1.01 * best:
            y[s] = 1
    tmp = OUT / f"train_{i}.tmp.npz"
    np.savez_compressed(tmp, X=X, y=y, best=best, highs_solved=chosen is not None)
    tmp.rename(OUT / f"train_{i}.npz")
    return i


def data():
    if not (TRAIN / "manifest.json").is_file():
        subprocess.run([sys.executable, "generate_scaling_data.py", "--graph", "almaty_graph_data/almaty_center_4km.graphml",
                        "--output-dir", str(TRAIN), "--sizes", "70", "--instances-per-size", str(COUNT),
                        "--seed", str(SEED)], cwd=l8.ROOT, check=True)
    todo = [i for i in range(COUNT) if not (OUT / f"train_{i}.npz").is_file()]
    print(f"{len(todo)} instances to label", flush=True)
    with Pool(4) as pool:
        for n, i in enumerate(pool.imap_unordered(label, todo), 1):
            free = shutil.disk_usage(OUT).free / 1e6
            if n % 20 == 0 or n == len(todo):
                print(f"{n}/{len(todo)} labelled, disk free {free:.0f} MB", flush=True)
            if free < 150:
                pool.terminate()
                raise SystemExit("less than 150 MB free: stopped; free some space and rerun")


def train():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    files = sorted(OUT.glob("train_*.npz"), key=lambda f: int(f.stem.split("_")[1]))
    parts = [np.load(f) for f in files]
    cut = int(0.9 * len(parts))
    X = np.vstack([d["X"] for d in parts[:cut]])
    y = np.concatenate([d["y"] for d in parts[:cut]])
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                           early_stopping=False, random_state=0).fit(X, y)
    (OUT / "model.pkl").write_bytes(pickle.dumps(model))
    auc = [roc_auc_score(d["y"], model.predict_proba(d["X"])[:, 1]) for d in parts[cut:]]
    base = [roc_auc_score(d["y"], d["X"][:, 5] * 1000 - d["X"][:, 6]) for d in parts[cut:]]
    print(f"trained on {cut} instances ({len(y)} routes, {int(y.sum())} positive)")
    print(f"held-out {len(parts) - cut} instances, ranking AUC: model {np.mean(auc):.3f}, LP rule {np.mean(base):.3f}")


def eval_job(i):
    model = pickle.loads((OUT / "model.pkl").read_bytes())
    p = l8.problems(l8.CONFIRM, 70, [i])[0][1]
    X, _ = features(p)
    pr.SIZE = 400
    q = pr.restrict(p, -model.predict_proba(X)[:, 1])
    out = {"instance": i}
    for name, limit in (("highs10", 10), ("highs60", 60)):
        chosen, bound = q.milp(limit)
        out[name] = None if chosen is None else q.total(chosen)
        out[name + "_bound"] = bound
    return out


def evaluate():
    with Pool(4) as pool:
        ml = {r["instance"]: r for r in pool.map(eval_job, pr.DEV)}
    (OUT / "eval_dev.json").write_text(json.dumps(list(ml.values())))
    sweep = rs.read(pr.OUT / "size_sweep.jsonl")
    lp = {r["instance"]: r for r in sweep if r["size"] == 400}
    best = {i: min([pr.night_best(i)[1], ml[i]["highs60"]] + [r[k] for r in sweep if r["instance"] == i
                   for k in ("highs10", "highs60") if r[k] is not None]) for i in pr.DEV}
    print("  #   LP 10s   ML 10s   LP 60s   ML 60s   (gap %, 400 routes)")
    rows = []
    for i in pr.DEV:
        rows.append([np.nan if r[k] is None else 100 * (r[k] / best[i] - 1)
                     for k in ("highs10", "highs60") for r in (lp[i], ml[i])])
        print(f"{i:3d} " + " ".join(f"{v:8.2f}" for v in rows[-1]))
    mean = np.nanmean(rows, axis=0)
    print("mean" + " ".join(f"{v:8.2f}" for v in mean))
    wins = sum(r[3] < r[2] - 1e-6 for r in rows)
    losses = sum(r[3] > r[2] + 1e-6 for r in rows)
    print(f"60 s: model better on {wins}, worse on {losses} of 8; ML/LP loss ratio {mean[3] / mean[2]:.2f}; "
          f"criterion (<= 0.50): {'PASS' if mean[3] <= 0.5 * mean[2] else 'FAIL'}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["data", "train", "eval"])
    step = p.parse_args().step
    OUT.mkdir(parents=True, exist_ok=True)
    {"data": data, "train": train, "eval": evaluate}[step]()


if __name__ == "__main__":
    main()
