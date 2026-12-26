#!/usr/bin/env python3
"""Retrain the penalty-predicting GNN on answers of Amplify AE in Qubo mode.

Why: the old GNN was trained on local SQA; on AE (which optimises the distance term much
harder) its penalties let capacity be violated (overnight run 2026-12-13: 0/16 feasible at
N=15 and N=20).  Here the *reward comes from AE itself*.

Pipeline (surrogate / offline, as in the project's earlier "surrogate GNN"):
  probe     ~20 min, 54 AE jobs   (done 12-13) what range of penalties is worth labelling?
  repeat    ~1.5 h, 288 AE jobs   (--reps 3 --configs ...) more AE runs of chosen configs on the 48 holdout instances
  noise     ~13 min, 24 AE jobs   how much does one AE run scatter at N=12..20 (same config repeated)?
  label     hours,   resumable    AE on a shared grid of penalty configs for N=10..15 training
                                  instances (experiments/training_data_center.json)
  train     seconds, no AE        GNN critic: P(feasible) and expected gap for (graph, config) pairs;
                                  at inference it picks the best config with P(feasible) >= 0.85
  validate  ~40 min, 96 AE jobs   Fresh AE runs with the GNN's config vs the best static config
                                  on the 48 holdout instances (N=10/15/20); compared with the
                                  SQA-trained GNN and the fixed configs from the overnight run

Usage (from GNN_QUBO, with ~/qubo-env/bin/python):
  python ae_gnn_retrain.py probe
  python ae_gnn_retrain.py label --per-n 8 --lhs 13
  python ae_gnn_retrain.py train
  python ae_gnn_retrain.py validate            # add --report-only to only print the tables
The AE token is read from ../secret_keys/fixstartsamplify (same as the other scripts).
All stages resume: finished jobs are skipped.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from amplify import solve

import overnight_ae_gnn as oa            # AE helpers: client, QUBO->Amplify, instance loaders
from src.qubo_builder import build_cvrp_qubo

ROOT = oa.ROOT
OUT = ROOT / "experiments" / "ae_retrain"
OUT.mkdir(parents=True, exist_ok=True)
TRAIN_FILE = ROOT / "experiments" / "training_data_center.json"
HOLDOUT_DIR = ROOT / "data" / "instances" / "center4km_holdout"
PHASE2_FILE = ROOT / "experiments" / "overnight_ae_gnn" / "phase2_gnn_vs_fixed.jsonl"

# Search space (log-uniform), set after the probe of 2026-12-13: a strong capacity penalty returns more
# raw-feasible solutions but a worse best answer (N=12 mean gap 10.6% at lambda_capacity=0.3 vs 29% at 300),
# and lambda_visit=1.5 (new_best) never gave a feasible answer, so the box covers lambda_capacity 0.05..3 and
# lambda_visit 2..12.  The earlier box (lambda_capacity up to 300) would have spent two thirds of the run
# in the worse region.
RANGES = {"lambda_visit": (2.0, 12.0), "lambda_slot": (0.2, 4.0),
          "lambda_capacity": (0.05, 3.0), "dist_scale": (5e-5, 1e-3)}
KEYS = list(RANGES)
INFEASIBLE_GAP = 100.0                  # penalised gap (pp) used for infeasible jobs in averages / targets


# ───────────────────────── configs and instances ─────────────────────────

def lhs_configs(n: int, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    u = np.stack([(rng.permutation(n) + rng.random(n)) / n for _ in KEYS], axis=1)
    out = []
    for row in u:
        out.append({k: float(np.exp(np.log(lo) + row[i] * (np.log(hi) - np.log(lo))))
                    for i, (k, (lo, hi)) in enumerate(RANGES.items())})
    return out


def config_table(n_lhs: int) -> list[dict]:
    table = [{"id": f"base_{name}", "cfg": cfg} for name, cfg in oa.FIXED_CONFIGS.items()]
    table += [{"id": f"lhs_{i:02d}", "cfg": c} for i, c in enumerate(lhs_configs(n_lhs))]
    return table


NY20_FILE = ROOT / "data" / "instances" / "newyork4km_small" / "N20.json"


def demand_ok(e: dict) -> bool:
    """Necessary condition for a CVRP instance to be solvable: total demand fits the fleet.  Many stored
    training instances violate it (e.g. N=11, K=2) and can never have a feasible answer, whatever the penalties."""
    return sum(e["demands_list"]) <= e["num_vehicles"] * e["vehicle_capacity"] and e.get("capacity_audit_feasible", True)


def all_train_entries() -> dict[str, dict]:
    """key -> entry for every instance the labels may refer to."""
    out = {f"c{e['instance_idx']}": e for e in json.loads(TRAIN_FILE.read_text())}
    if NY20_FILE.exists():
        out.update({f"ny20_{e['instance_idx']}": e for e in json.loads(NY20_FILE.read_text())})
    return out


def train_instances(per_n: int, sizes=range(10, 16), extra_ny20: bool = False) -> list[tuple[str, dict]]:
    """(key, entry) pairs: per_n center instances for each N, interleaved across sizes so a partial run is
    balanced; with extra_ny20 the 8 New York N=20 instances are added (N=20 is otherwise not covered)."""
    data = json.loads(TRAIN_FILE.read_text())
    by = defaultdict(list)
    for e in data:
        if demand_ok(e):
            by[e["n_customers"]].append(e)
    rng = np.random.default_rng(0)
    lists = []
    for n in sizes:
        pool = by.get(n, [])
        pick = sorted(rng.permutation(len(pool))[:per_n])
        lists.append([(f"c{pool[i]['instance_idx']}", pool[i]) for i in pick])
    if extra_ny20 and NY20_FILE.exists():
        lists.append([(f"ny20_{e['instance_idx']}", e) for e in json.loads(NY20_FILE.read_text()) if demand_ok(e)])
    out = []
    for i in range(max((len(l) for l in lists), default=0)):
        for lst in lists:
            if i < len(lst):
                out.append(lst[i])
    return out


_REF: dict = {}


def ortools_ref(entry: dict, key) -> float | None:
    if key not in _REF:
        _REF[key] = oa.solve_ortools(oa.parse_instance(entry, int(entry.get("instance_idx", 0))), 2.0).get("total_distance_m")
    return _REF[key]


def gap_of(rec: dict) -> float | None:
    if rec.get("best_repaired_m") is None or not rec.get("ortools_m"):
        return None
    return 100.0 * (rec["best_repaired_m"] / rec["ortools_m"] - 1.0)


def penalised(g: float | None) -> float:
    return INFEASIBLE_GAP if g is None else min(g, INFEASIBLE_GAP)


# ───────────────────────── one AE job ─────────────────────────

def ae_qubo_job(entry: dict, cfg: dict, time_ms: int) -> dict:
    cvrp = oa.repo_instance(entry)
    qr = build_cvrp_qubo(cvrp, **cfg)
    n = qr.Q.shape[0]
    if n > 8000:
        raise ValueError(f"{n} variables > 8000 (AE free plan limit)")
    model, x, _ = oa.qubo_to_amplify_model(qr.Q)
    client = oa.make_ae_client(time_ms, mode="Qubo")
    t0 = time.perf_counter()
    result = solve(model, client)
    wall = time.perf_counter() - t0
    result.filter_solution = False
    raw, rep, n_once, n_feas = [], [], 0, 0
    for s in result:
        dec = qr.decode_solution(np.asarray(x.evaluate(s.values)))
        feasible = bool(dec["feasible"])
        fixed = dec if feasible else oa.repair_capacity(dec, cvrp)
        n_once += bool(dec["exactly_once"])
        n_feas += feasible
        raw.append(dec["total_distance"] if feasible else None)
        rep.append(fixed["total_distance"] if fixed else None)
    return {"qubo_vars": n, "wall_s": wall, "execution_s": result.execution_time.total_seconds(),
            "n_solutions": len(raw), "n_exactly_once": n_once, "n_raw_feasible": n_feas,
            "best_raw_m": oa.best_val(raw), "best_repaired_m": oa.best_val(rep)}


def fake_job(entry: dict, cfg: dict, time_ms: int) -> dict:
    """Synthetic response used only to test the pipeline offline (--fake): optimum near lambda_cap=20."""
    rng = np.random.default_rng(abs(hash((entry.get("instance_idx"), round(cfg["lambda_capacity"], 6)))) % 2**32)
    z = np.log(cfg["lambda_capacity"] / 0.3) ** 2 + 0.3 * np.log(cfg["lambda_visit"] / 6.0) ** 2
    ok = cfg["lambda_capacity"] > 0.12 and cfg["lambda_visit"] > 2.5
    ref = 30000.0 + 1000 * len(entry["customers"])
    best = ref * (1 + (0.02 + 0.05 * z + 0.01 * rng.random()) / 1.0) if ok else None
    return {"qubo_vars": 0, "wall_s": 0.0, "execution_s": 0.0, "n_solutions": 1, "n_exactly_once": 1,
            "n_raw_feasible": int(ok), "best_raw_m": best, "best_repaired_m": best, "_fake_ref": ref}


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def append(path: Path, rec: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(rec, default=float) + "\n")


class Runner:
    """Runs jobs in order, logs them, stops after 5 failures in a row (a bad token fails fast)."""

    def __init__(self, log: Path, key_fn, fake: bool, time_ms: int):
        self.log, self.key_fn, self.fake, self.time_ms = log, key_fn, fake, time_ms
        self.done = {key_fn(r) for r in read_jsonl(log) if "error" not in r}
        self.fails = 0
        self.completed = 0

    def run(self, entry: dict, cfg: dict, meta: dict) -> dict | None:
        key = self.key_fn(meta)
        if key in self.done:
            return None
        try:
            rec = (fake_job if self.fake else ae_qubo_job)(entry, cfg, self.time_ms)
            ref = rec.pop("_fake_ref", None) if self.fake else None
            ortools = ref if self.fake else ortools_ref(entry, (meta.get("set"), meta["size"], meta["instance"]))
            rec = {**meta, "config": cfg, "ortools_m": ortools, **rec, "utc": oa.now_utc()}
            append(self.log, rec)
            self.done.add(key)
            self.fails = 0
            self.completed += 1
            return rec
        except Exception as e:                                                  # noqa: BLE001
            msg = str(e)[:300]
            token = os.environ.get("AMPLIFY_AE_TOKEN", "")
            if token:
                msg = msg.replace(token, "***")
            append(self.log, {**meta, "config": cfg, "error": msg, "utc": oa.now_utc()})
            self.fails += 1
            print(f"  ERROR {meta}: {msg}")
            if self.fails >= 5:
                raise SystemExit("STOPPING: 5 failures in a row (details are in the log; re-run to resume)")
            return None


def need_token(args):
    if args.fake:
        return
    path = Path(args.keys).expanduser()
    found = oa.load_keys(path) if path.is_file() else []
    print(f"keys found: {', '.join(found) or 'none'}")
    if not os.environ.get("AMPLIFY_AE_TOKEN"):
        raise SystemExit("No AE token (AE/... line in the key file, or export AMPLIFY_AE_TOKEN)")


def fmt_cfg(c: dict) -> str:
    return f"lv={c['lambda_visit']:.2f} ls={c['lambda_slot']:.2f} lc={c['lambda_capacity']:.2f} ds={c['dist_scale']:.1e}"


# ───────────────────────── stage: probe ─────────────────────────

PROBE_CFGS = ([{"lambda_visit": 4.0, "lambda_slot": 1.0, "lambda_capacity": c, "dist_scale": 1e-4} for c in (0.3, 3, 30, 300)]
              + [{"lambda_visit": 10.0, "lambda_slot": 3.0, "lambda_capacity": c, "dist_scale": 3e-4} for c in (3, 30, 300)]
              + [oa.FIXED_CONFIGS["new_best"], oa.FIXED_CONFIGS["aggressive"]])   # the two that failed at N=15/20 overnight


def stage_probe(args):
    need_token(args)
    entries = ([pair for n in (12, 15) for pair in train_instances(2, sizes=[n])]
               + train_instances(0, sizes=[], extra_ny20=True)[:2])      # 2 x N=12, 2 x N=15, 2 x N=20 (NY)
    log = OUT / ("probe_fake.jsonl" if args.fake else "probe.jsonl")
    runner = Runner(log, lambda r: (r["size"], r["instance"], r["cfg_i"]), args.fake, args.time_ms)
    print(f"probe: {len(entries)} instances x {len(PROBE_CFGS)} configs = {len(entries) * len(PROBE_CFGS)} jobs")
    for key, e in entries:
        for i, cfg in enumerate(PROBE_CFGS):
            meta = {"set": "train", "size": e["n_customers"], "instance": key, "cfg_i": i}
            rec = runner.run(e, cfg, meta)
            if rec:
                g = gap_of(rec)
                print(f"  N={meta['size']} {meta['instance']:<8} cfg{i} {fmt_cfg(cfg)}  "
                      f"raw-feasible {rec['n_raw_feasible']}/{rec['n_solutions']}  gap={'-' if g is None else f'{g:+.1f}%'}")
    rows = [r for r in read_jsonl(log) if "error" not in r]
    print("\nprobe summary (per config): jobs with a feasible repaired answer / mean gap among them")
    for i, cfg in enumerate(PROBE_CFGS):
        rs = [r for r in rows if r["cfg_i"] == i]
        gs = [gap_of(r) for r in rs if gap_of(r) is not None]
        print(f"  cfg{i} {fmt_cfg(cfg)}  feasible {len(gs)}/{len(rs)}  mean gap {np.mean(gs) if gs else float('nan'):.1f}%")


# ───────────────────────── stage: noise ─────────────────────────

def stage_noise(args):
    """Repeat one fixed config on a few instances: how much does a single AE run scatter at N=12..20?"""
    need_token(args)
    entries = (train_instances(1, sizes=[12, 13, 14, 15]) + train_instances(0, sizes=[], extra_ny20=True)[:2])
    cfg = oa.FIXED_CONFIGS["aggressive"]
    log = OUT / ("noise_fake.jsonl" if args.fake else "noise.jsonl")
    runner = Runner(log, lambda r: (r["instance"], r["rep"]), args.fake, args.time_ms)
    print(f"noise: {len(entries)} instances x {args.reps} repeats of 'aggressive' = {len(entries) * args.reps} jobs")
    for key, e in entries:
        if not args.fake and ortools_ref(e, ("train", e["n_customers"], key)) is None:
            print(f"  skip {key}: unsolvable")
            continue
        for rep in range(args.reps):
            runner.run(e, cfg, {"set": "train", "size": e["n_customers"], "instance": key, "rep": rep})
    rows = [r for r in read_jsonl(log) if "error" not in r]
    print("\nrepeat scatter of the same config (gap % to OR-Tools; None = no feasible answer):")
    sds = []
    for key in dict.fromkeys(r["instance"] for r in rows):
        rs = sorted([r for r in rows if r["instance"] == key], key=lambda r: r["rep"])
        gs = [gap_of(r) for r in rs]
        f = [g for g in gs if g is not None]
        if len(f) >= 2:
            sds.append(np.std(f, ddof=1))
        print(f"  N={rs[0]['size']} {key:<8} {[None if g is None else round(g, 1) for g in gs]}"
              + (f"   sd {np.std(f, ddof=1):.1f} pp" if len(f) >= 2 else ""))
    if sds:
        print(f"pooled within-instance sd: {np.sqrt(np.mean(np.square(sds))):.1f} pp  "
              f"(differences between configs smaller than ~2x this are not distinguishable from noise with one run each)")


# ───────────────────────── stage: label ─────────────────────────

def stage_label(args):
    need_token(args)
    table = config_table(args.lhs)
    cfg_file = OUT / "configs.json"
    if cfg_file.exists():
        saved = json.loads(cfg_file.read_text())
        if [c["id"] for c in saved["table"]] != [c["id"] for c in table]:
            raise SystemExit(f"{cfg_file} has a different config table; use the same --lhs or move the old file")
    else:
        cfg_file.write_text(json.dumps({"ranges": RANGES, "table": table}, indent=1))
    entries = train_instances(args.per_n, extra_ny20=args.extra_ny20)
    log = OUT / ("labels_fake.jsonl" if args.fake else "labels.jsonl")
    runner = Runner(log, lambda r: (r["instance"], r["config_id"]), args.fake, args.time_ms)
    total = len(entries) * len(table)
    print(f"label: {len(entries)} instances x {len(table)} configs = {total} jobs, "
          f"{len(runner.done)} already done, ~{(total - len(runner.done)) * 24 / 3600:.1f} h at 24 s/job")
    t0 = time.time()
    skipped = []
    for k, (key, e) in enumerate(entries):
        if not args.fake and ortools_ref(e, ("train", e["n_customers"], key)) is None:
            skipped.append(key)
            print(f"  skip {key} (N={e['n_customers']}): OR-Tools finds no feasible solution")
            continue
        for c in table:
            meta = {"set": "train", "size": e["n_customers"], "instance": key, "config_id": c["id"]}
            rec = runner.run(e, c["cfg"], meta)
            if rec and runner.completed % 20 == 0:
                print(f"  [{runner.completed} new, instance {k + 1}/{len(entries)}] {(time.time() - t0) / 60:.0f} min elapsed")
    print(f"label done: {runner.completed} new records -> {log}; skipped unsolvable instances: {skipped or 'none'}")


# ───────────────────────── stage: train ─────────────────────────

def load_label_table(fake: bool):
    cfg = json.loads((OUT / "configs.json").read_text())
    table = cfg["table"]
    rows = [r for r in read_jsonl(OUT / ("labels_fake.jsonl" if fake else "labels.jsonl")) if "error" not in r]
    gaps = defaultdict(dict)                                    # instance -> config_id -> gap or None
    for r in rows:
        gaps[r["instance"]][r["config_id"]] = gap_of(r)
    complete = {i: g for i, g in gaps.items() if len(g) == len(table)}
    return table, complete


def norm_z(cfgs: list[dict]) -> np.ndarray:
    lo = np.log([RANGES[k][0] for k in KEYS])
    hi = np.log([RANGES[k][1] for k in KEYS])
    return (np.log([[c[k] for k in KEYS] for c in cfgs]) - (lo + hi) / 2) / ((hi - lo) / 2)


def make_critic(init: str | None = None):
    """GNN encoder (same conv layers as the old PolicyGNN) + head scoring (graph, config) pairs.

    Outputs for each pair: a feasibility logit and the expected gap/20 if feasible.  Used instead of a
    direct "predict the 4 penalties" head, because averaging several good-but-scattered configs in log
    space lands on the edge of the feasible region (seen in the offline test), whereas scoring candidates
    and taking the best one respects that edge.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch_geometric.nn import global_mean_pool, global_max_pool

    class Critic(nn.Module):
        def __init__(self):
            super().__init__()
            self.base = oa.PolicyGNN()                  # reuse conv / batch-norm / edge layers
            self.q = nn.Sequential(nn.Linear(128 + 4, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 2))

        def embed(self, data):
            b = self.base
            x, ei = data.x, data.edge_index
            batch = data.batch if getattr(data, "batch", None) is not None else torch.zeros(x.size(0), dtype=torch.long)
            ea = b.ep(data.edge_attr)
            x = F.elu(b.bn(b.c1(x, ei, edge_attr=ea)))
            x = b.c2(x, ei, edge_attr=ea)
            return torch.cat([global_mean_pool(x, batch), global_max_pool(x, batch)], 1)

        def score(self, emb, z):
            out = self.q(torch.cat([emb, z], 1))
            return out[:, 0], out[:, 1]

    m = Critic()
    if init:
        m.base.load_state_dict(torch.load(init, weights_only=True))
    return m


def denorm(z: np.ndarray) -> list[dict]:
    lo = np.log([RANGES[k][0] for k in KEYS])
    hi = np.log([RANGES[k][1] for k in KEYS])
    v = np.exp(np.clip(z, -1, 1) * ((hi - lo) / 2) + (lo + hi) / 2)
    return [{k: float(row[i]) for i, k in enumerate(KEYS)} for row in v]


def critic_choose(model, entry: dict, grid: list[dict], n_jitter: int = 15, sigma: float = 0.12,
                  p_min: float = 0.85) -> tuple[dict, dict]:
    """Best config for one instance: min expected penalised gap among candidates with P(feasible) >= p_min.

    Candidates are the labelled grid configs plus small jitters around them (sigma in normalised log units),
    so the critic is only used where it has seen data; a search over the whole box finds the places where the
    critic is wrong in its own favour (checked offline: it picked an unlabelled corner of the box).
    """
    import torch
    g = oa.build_graph(np.asarray(entry["dist_matrix"], float), entry["demands_list"], len(entry["customers"]) + 1)
    Zg = norm_z(grid)
    rng = np.random.default_rng(123)
    Zc = np.concatenate([Zg] + [Zg + rng.normal(0, sigma, Zg.shape) for _ in range(n_jitter)])
    cands = grid + denorm(Zc[len(grid):])
    Z = torch.tensor(norm_z(cands), dtype=torch.float32)
    model.eval()
    with torch.no_grad():
        emb = model.embed(g)
        logit, gp = model.score(emb.repeat(len(cands), 1), Z)
    p = torch.sigmoid(logit).numpy()
    est = p * np.clip(gp.numpy() * 20.0, -5, INFEASIBLE_GAP) + (1 - p) * INFEASIBLE_GAP
    ok = p >= p_min
    i = int(np.argmin(np.where(ok, est, np.inf))) if ok.any() else int(np.argmax(p))
    return cands[i], {"p_feasible": float(p[i]), "est_gap": float(est[i]), "n_ok": int(ok.sum()), "n_cand": len(cands)}


def stage_train(args):
    import torch
    import torch.nn.functional as F
    from torch_geometric.data import Batch
    if not oa.HAS_GNN:
        raise SystemExit(f"GNN code not importable: {oa.GNN_IMPORT_ERROR}")
    table, gaps = load_label_table(args.fake)
    data = all_train_entries()
    ids = sorted(gaps)
    G = np.array([[penalised(gaps[i][c["id"]]) for c in table] for i in ids])         # [n, C]
    feas = np.array([[gaps[i][c["id"]] is not None for c in table] for i in ids])
    keep = feas.any(axis=1)
    print(f"{len(ids)} fully labelled instances, {int(keep.sum())} with at least one feasible config; "
          f"{feas.mean() * 100:.0f}% of (instance, config) pairs feasible")
    ids = [i for i, k in zip(ids, keep) if k]
    G, feas = G[keep], feas[keep]
    if len(ids) < 6:
        raise SystemExit("too few labelled instances to train; run `label` longer")
    C = len(table)
    Z = norm_z([c["cfg"] for c in table])                                                # [C, 4]
    graphs = [oa.build_graph(np.asarray(data[i]["dist_matrix"], float), data[i]["demands_list"], len(data[i]["customers"]) + 1)
              for i in ids]
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(ids))
    n_val = max(3, int(len(ids) * args.val_frac))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    torch.manual_seed(args.seed)
    Zt = torch.tensor(Z, dtype=torch.float32)
    feas_t = torch.tensor(feas, dtype=torch.float32)
    gap_t = torch.tensor(np.clip(G, -5, INFEASIBLE_GAP) / 20.0, dtype=torch.float32)

    if args.mode == "regress":
        # ablation: regress onto the softmax-weighted mean of good configs in log space
        model = oa.PolicyGNN()
        if args.init:
            model.load_state_dict(torch.load(args.init, weights_only=True))
        lo = np.log([RANGES[k][0] for k in KEYS]); hi = np.log([RANGES[k][1] for k in KEYS])
        c_t = torch.tensor((lo + hi) / 2, dtype=torch.float32); h_t = torch.tensor((hi - lo) / 2, dtype=torch.float32)
        Wt = np.where(feas, np.exp(-(G - G.min(axis=1, keepdims=True)) / max(args.tau, 1e-6)), 0.0)
        Wt = torch.tensor(Wt / Wt.sum(axis=1, keepdims=True), dtype=torch.float32)

        def loss_on(idx, train):
            model.train(train)
            batch = Batch.from_data_list([graphs[j] for j in idx])
            with torch.set_grad_enabled(train):
                m, _ = model(batch)
                zh = (m - c_t) / h_t
                d2 = ((zh[:, None, :] - Zt[None, :, :]) ** 2).sum(-1)
                return (Wt[idx] * d2).sum(1).mean()
    else:
        model = make_critic(args.init)

        def loss_on(idx, train):
            model.train(train)
            batch = Batch.from_data_list([graphs[j] for j in idx])
            with torch.set_grad_enabled(train):
                emb = model.embed(batch)
                logit, gp = model.score(emb.repeat_interleave(C, 0), Zt.repeat(len(idx), 1))
                f = feas_t[idx].reshape(-1)
                bce = F.binary_cross_entropy_with_logits(logit, f)
                mask = f > 0.5
                hub = F.smooth_l1_loss(gp[mask], gap_t[idx].reshape(-1)[mask]) if mask.any() else logit.sum() * 0
                return bce + hub

    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best, best_state, since = 1e9, None, 0
    for ep in range(1, args.epochs + 1):
        opt.zero_grad()
        l = loss_on(tr_idx, True)
        l.backward()
        opt.step()
        if ep % 10 == 0:
            with torch.no_grad():
                lv = loss_on(val_idx, False).item()
            if lv < best - 1e-5:
                best, since = lv, 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                since += 1
            if ep % 50 == 0:
                print(f"  epoch {ep}: train {l.item():.4f}  val {lv:.4f}  (best val {best:.4f})")
            if since >= args.patience:
                print(f"  early stop at epoch {ep}")
                break
    model.load_state_dict(best_state)
    torch.save(model.state_dict(), OUT / ("gnn_ae_fake.pt" if args.fake else "gnn_ae.pt"))

    # Offline proxy restricted to the labelled grid: which grid config would the model choose, and what
    # did that config really score on the held-out instances?
    Gv = G[val_idx]
    static = int(G[tr_idx].mean(0).argmin())
    model.eval()
    chosen = []
    with torch.no_grad():
        if args.mode == "critic":
            emb = model.embed(Batch.from_data_list([graphs[j] for j in val_idx]))
            logit, gp = model.score(emb.repeat_interleave(C, 0), Zt.repeat(len(val_idx), 1))
            p = torch.sigmoid(logit).numpy().reshape(len(val_idx), C)
            est = p * np.clip(gp.numpy().reshape(len(val_idx), C) * 20, -5, INFEASIBLE_GAP) + (1 - p) * INFEASIBLE_GAP
            acc = ((logit.numpy().reshape(len(val_idx), C) > 0) == feas[val_idx]).mean()
            print(f"\nfeasibility accuracy on held-out (instance, config) pairs: {acc * 100:.0f}% "
                  f"(always-majority: {max(feas[val_idx].mean(), 1 - feas[val_idx].mean()) * 100:.0f}%)")
            for r in range(len(val_idx)):
                okc = np.where(p[r] >= 0.85)[0]
                chosen.append(int(okc[np.argmin(est[r, okc])]) if len(okc) else int(np.argmax(p[r])))
        else:
            m, _ = model(Batch.from_data_list([graphs[j] for j in val_idx]))
            zh = ((m - torch.tensor(norm_z([c["cfg"] for c in table]).mean(0) * 0)).numpy())
            lo = np.log([RANGES[k][0] for k in KEYS]); hi = np.log([RANGES[k][1] for k in KEYS])
            zh = (m.numpy() - (lo + hi) / 2) / ((hi - lo) / 2)
            chosen = list(((zh[:, None, :] - Z[None, :, :]) ** 2).sum(-1).argmin(1))
    print(f"\noffline check on {len(val_idx)} held-out instances, choice restricted to the {C} labelled configs "
          f"(penalised gap, infeasible = {INFEASIBLE_GAP:.0f}):")
    print(f"  model's choice             mean {np.mean([Gv[r, c] for r, c in enumerate(chosen)]):6.1f}   "
          f"feasible {sum(Gv[r, c] < INFEASIBLE_GAP for r, c in enumerate(chosen))}/{len(val_idx)}")
    print(f"  best static ({table[static]['id']}: {fmt_cfg(table[static]['cfg'])})  mean {Gv[:, static].mean():6.1f}   "
          f"feasible {int((Gv[:, static] < INFEASIBLE_GAP).sum())}/{len(val_idx)}")
    print(f"  oracle (best per instance)  mean {Gv.min(1).mean():6.1f}   feasible {int((Gv.min(1) < INFEASIBLE_GAP).sum())}/{len(val_idx)}")
    for name in ("base_aggressive", "base_new_best", "base_balanced"):
        j = [c["id"] for c in table].index(name)
        print(f"  {name:<28}  mean {Gv[:, j].mean():6.1f}   feasible {int((Gv[:, j] < INFEASIBLE_GAP).sum())}/{len(val_idx)}")
    meta = {"mode": args.mode, "ranges": RANGES, "keys": KEYS, "static_best": table[static], "table": table,
            "n_train": len(tr_idx), "n_val": len(val_idx), "best_val_loss": best, "tau": args.tau}
    (OUT / "train_meta.json").write_text(json.dumps(meta, indent=1, default=float))
    print(f"saved model and train_meta.json to {OUT}")


# ───────────────────────── stage: validate ─────────────────────────

def load_model(meta: dict, fake: bool):
    import torch
    state = torch.load(OUT / ("gnn_ae_fake.pt" if fake else "gnn_ae.pt"), weights_only=True)
    if meta["mode"] == "regress":
        model = oa.PolicyGNN()
    else:
        model = make_critic()
    model.load_state_dict(state)
    model.eval()
    return model


def predict_cfg(model, entry: dict, meta: dict) -> tuple[dict, dict]:
    if meta["mode"] == "critic":
        return critic_choose(model, entry, grid=[c["cfg"] for c in meta["table"]])
    import torch
    g = oa.build_graph(np.asarray(entry["dist_matrix"], float), entry["demands_list"], len(entry["customers"]) + 1)
    with torch.no_grad():
        m, _ = model(g)
    v = np.exp(m.numpy().flatten())
    return {k: float(np.clip(v[i], *RANGES[k])) for i, k in enumerate(KEYS)}, {}


def summarise(rows: list[dict], label: str) -> tuple[str, dict]:
    gs = [gap_of(r) for r in rows]
    feas = [g for g in gs if g is not None]
    raw = sum(1 for r in rows if r.get("best_raw_m") is not None)
    line = (f"  {label:<26}{len(rows):>4}{len(feas):>6}/{len(rows):<3}{raw:>5}/{len(rows):<3}"
            f"{(np.mean(feas) if feas else float('nan')):>12.2f}{np.mean([penalised(g) for g in gs]):>12.1f}")
    return line, {(r["size"], r["instance"]): gap_of(r) for r in rows}


def stage_validate(args):
    meta = json.loads((OUT / "train_meta.json").read_text()) if (OUT / "train_meta.json").exists() else None
    log = OUT / ("validate_fake.jsonl" if args.fake else "validate.jsonl")
    if not args.report_only:
        if not oa.HAS_GNN:
            raise SystemExit(f"GNN code not importable: {oa.GNN_IMPORT_ERROR}")
        if meta is None:
            raise SystemExit("run `train` first")
        need_token(args)
        model = load_model(meta, args.fake)
        static_cfg = meta["static_best"]["cfg"]
        ref_p2 = {(r["size"], r["instance"]): r["ortools_m"] for r in read_jsonl(PHASE2_FILE) if "error" not in r}
        runner = Runner(log, lambda r: (r["size"], r["instance"], r["name"]), args.fake, args.time_ms)
        insts = oa.load_instances(HOLDOUT_DIR, [10, 15, 20], limit=0)
        total = sum(len(v) for v in insts.values()) * 2
        print(f"validate: {total} jobs, {len(runner.done)} already done")
        for i in range(max(len(v) for v in insts.values())):
            for size, rows in sorted(insts.items()):
                if i >= len(rows):
                    continue
                e = rows[i]
                number = e.get("instance_idx", i)
                if (size, number) in ref_p2:
                    _REF[("holdout", size, number)] = ref_p2[(size, number)]
                pred, info = predict_cfg(model, e, meta)
                for name, cfg in (("gnn_ae", pred), ("static_best", static_cfg)):
                    rec = runner.run(e, cfg, {"set": "holdout", "size": size, "instance": number, "name": name,
                                               **({"pred": info} if name == "gnn_ae" else {})})
                    if rec:
                        g = gap_of(rec)
                        print(f"  N={size} #{number:<3} {name:<12} {fmt_cfg(cfg)}  gap={'-' if g is None else f'{g:+.1f}%'}")
    # report
    mine = defaultdict(list)
    for r in read_jsonl(log):
        if "error" not in r:
            mine[(r["size"], r["name"])].append(r)
    old = defaultdict(list)
    for r in read_jsonl(PHASE2_FILE):
        if "error" not in r:
            old[(r["size"], r["solver"].replace("gnn-qubo-", ""))].append(r)
    sys.argv = sys.argv[:1]                                           # analyze_overnight reads argv at import
    from analyze_overnight import paired, fmt_pair
    for size in (10, 15, 20):
        print(f"\nN={size}   (training coverage at N=20: the 8 New York instances only)" if size == 20 else f"\nN={size}")
        print(f"  {'config':<26}{'jobs':>4}{'feasible':>10}{'raw-feas':>9}{'gap|feas %':>12}{'gap|pen %':>12}")
        series = {}
        for name, rows in (("gnn_ae (AE-trained)", mine.get((size, "gnn_ae"))), ("static_best (AE labels)", mine.get((size, "static_best"))),
                           ("gnn_rl (SQA-trained)", old.get((size, "gnn_rl"))), ("aggressive", old.get((size, "aggressive"))),
                           ("balanced", old.get((size, "balanced"))), ("new_best", old.get((size, "new_best")))):
            if rows:
                line, series[name] = summarise(rows, name)
                print(line)
        g = series.get("gnn_ae (AE-trained)")
        if g:
            for other in ("static_best (AE labels)", "aggressive", "balanced", "gnn_rl (SQA-trained)"):
                if other in series:
                    print(fmt_pair(f"gnn_ae vs {other}", paired(g, series[other])))
    print("\ngap|feas = mean gap to OR-Tools over jobs with a feasible repaired answer; "
          f"gap|pen = infeasible jobs counted as {INFEASIBLE_GAP:.0f} pp.  Negative paired diff = gnn_ae is better.")


# ───────────────────────── stage: repeat ─────────────────────────

def _boot_ci(x, n=10000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def _sign_p(wins: int, losses: int) -> float:
    n, k = wins + losses, min(wins, losses)
    if n == 0:
        return 1.0
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def stage_repeat(args):
    """Repeat configs on the 48 holdout instances (N=10/15/20, 16 each) so that comparisons rest on several AE runs
    per instance, not one.  Runs already made (validate.jsonl: static_best, gnn_ae; overnight phase 2: aggressive,
    balanced) count as run 0; the new ones (repeat.jsonl) are added to them.  Which configs to run: --configs."""
    if not (OUT / "train_meta.json").exists():
        raise SystemExit("run `train` first (static_best comes from train_meta.json)")
    meta = json.loads((OUT / "train_meta.json").read_text())
    cfg_for = {"static_best": meta["static_best"]["cfg"], "aggressive": oa.FIXED_CONFIGS["aggressive"],
               "balanced": oa.FIXED_CONFIGS["balanced"]}
    names_run = [n.strip() for n in args.configs.split(",") if n.strip()]
    bad = [n for n in names_run if n not in cfg_for and n != "gnn_ae"]
    if bad:
        raise SystemExit(f"unknown config(s) {bad}; choose from static_best, aggressive, balanced, gnn_ae")
    log = OUT / ("repeat_fake.jsonl" if args.fake else "repeat.jsonl")
    if not args.report_only:
        need_token(args)
        model = None
        if "gnn_ae" in names_run:
            if not oa.HAS_GNN:
                raise SystemExit(f"GNN code not importable: {oa.GNN_IMPORT_ERROR}")
            model = load_model(meta, args.fake)
        ref_p2 = {(r["size"], r["instance"]): r["ortools_m"] for r in read_jsonl(PHASE2_FILE) if "error" not in r}
        runner = Runner(log, lambda r: (r["size"], r["instance"], r["name"], r["rep"]), args.fake, args.time_ms)
        insts = oa.load_instances(HOLDOUT_DIR, [10, 15, 20], limit=0)
        total = sum(len(v) for v in insts.values()) * len(names_run) * args.reps
        print(f"repeat: {total} jobs ({args.reps} new runs x {len(names_run)} configs [{', '.join(names_run)}] x 48 instances), "
              f"{len(runner.done)} already done; about {total * 18 / 3600:.1f} h at 18 s per job")
        t0, k = time.time(), 0
        for rep in range(args.reps):                      # rep-major: a partial run still has every instance
            for i in range(max(len(v) for v in insts.values())):
                for size, rows in sorted(insts.items()):
                    if i >= len(rows):
                        continue
                    e = rows[i]
                    number = e.get("instance_idx", i)
                    if (size, number) in ref_p2:
                        _REF[("holdout", size, number)] = ref_p2[(size, number)]
                    pred = info = None
                    if model is not None:
                        pred, info = predict_cfg(model, e, meta)
                    for name in names_run:
                        cfg = pred if name == "gnn_ae" else cfg_for[name]
                        extra = {"pred": info} if name == "gnn_ae" else {}
                        rec = runner.run(e, cfg, {"set": "holdout", "size": size, "instance": number, "name": name,
                                                   "rep": rep, **extra})
                        if rec:
                            k += 1
                            if k % 12 == 0:
                                print(f"  [{k} new, repeat {rep + 1}/{args.reps}, N={size}] {(time.time() - t0) / 60:.0f} min elapsed")
    # ---- report: every run of each (instance, config), old and new
    runs = defaultdict(list)                              # (size, instance, name) -> gaps (None = no feasible answer)
    single = defaultdict(list)                            # the one run per pair that existed before this stage
    for r in read_jsonl(OUT / "validate.jsonl"):
        if "error" not in r and r["name"] in ("static_best", "gnn_ae"):
            for d in (runs, single):
                d[(r["size"], r["instance"], r["name"])].append(gap_of(r))
    for r in read_jsonl(PHASE2_FILE):
        if "error" not in r and r["solver"] in ("gnn-qubo-aggressive", "gnn-qubo-balanced"):
            for d in (runs, single):
                d[(r["size"], r["instance"], r["solver"].replace("gnn-qubo-", ""))].append(gap_of(r))
    for r in read_jsonl(log):
        if "error" not in r:
            runs[(r["size"], r["instance"], r["name"])].append(gap_of(r))
    names = [n for n in ("static_best", "aggressive", "balanced", "gnn_ae") if any(k[2] == n for k in runs)]

    def inst_mean(gs):                                    # mean over runs, infeasible = INFEASIBLE_GAP
        return float(np.mean([penalised(g) for g in gs]))

    print("\nN    config        inst  runs  feasible  gap|feas %  gap|pen %  within-inst SD  between-inst SD")
    for size in (10, 15, 20, None):
        for name in names:
            keys = [k for k in runs if k[2] == name and (size is None or k[0] == size)]
            if not keys:
                continue
            allg = [g for k in keys for g in runs[k]]
            feas = [g for g in allg if g is not None]
            sds = [np.std([g for g in runs[k] if g is not None], ddof=1) for k in keys
                   if sum(g is not None for g in runs[k]) >= 2]
            btw = np.std([inst_mean(runs[k]) for k in keys], ddof=1) if len(keys) > 1 else float("nan")
            print(f"{'all' if size is None else size:<4} {name:<13}{len(keys):>4}{len(allg):>6}{len(feas):>5}/{len(allg):<4}"
                  f"{np.mean(feas) if feas else float('nan'):>10.2f}{np.mean([penalised(g) for g in allg]):>11.2f}"
                  f"{np.sqrt(np.mean(np.square(sds))) if sds else float('nan'):>14.2f}{btw:>16.2f}")
    print("\nA minus B, per instance (mean over runs; infeasible run = 100 pp); negative = A better.  "
          "Unit of replication = the instance.")
    pairs = [("static_best", "aggressive"), ("gnn_ae", "static_best"), ("gnn_ae", "aggressive"), ("gnn_ae", "balanced"),
             ("static_best", "balanced"), ("aggressive", "balanced")]
    for A, B in pairs:
        if A not in names or B not in names:
            continue
        print(f"\n  {A} minus {B}")
        for label, src in (("one run per pair", single), ("all runs", runs)):
            for size in (10, 15, 20, None):
                ids = sorted({(k[0], k[1]) for k in src if k[2] == A and (size is None or k[0] == size)
                              and (k[0], k[1], B) in src})
                if not ids:
                    continue
                d = [inst_mean(src[(a, b, A)]) - inst_mean(src[(a, b, B)]) for a, b in ids]
                m, lo, hi = _boot_ci(d)
                w, l = sum(x < 0 for x in d), sum(x > 0 for x in d)
                nr = np.mean([len(src[(a, b, A)]) + len(src[(a, b, B)]) for a, b in ids]) / 2
                print(f"    {label:<17} N={'all' if size is None else size:<4} n={len(d):>2} runs/pair~{nr:.1f}  mean {m:+6.2f}  "
                      f"95% CI [{lo:+6.2f}, {hi:+6.2f}]  better/worse {w}/{l}  sign-test p={_sign_p(w, l):.3f}")
    print("\nCI: bootstrap over instances (10000 resamples); sign test is two-sided exact; no correction for multiple comparisons.")


# ───────────────────────── main ─────────────────────────

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["probe", "noise", "repeat", "label", "train", "validate"])
    p.add_argument("--keys", default=str(ROOT.parent / "secret_keys" / "fixstartsamplify"))
    p.add_argument("--time-ms", type=int, default=10000)
    p.add_argument("--per-n", type=int, default=8, help="label: training instances per N (N=10..15)")
    p.add_argument("--extra-ny20", action=argparse.BooleanOptionalAction, default=True,
                   help="label: add the 8 New York N=20 instances so that N=20 is covered (default on)")
    p.add_argument("--configs", default="static_best,aggressive",
                   help="repeat: comma list of static_best, aggressive, balanced, gnn_ae")
    p.add_argument("--reps", type=int, default=4, help="noise: repeats per instance; repeat: new runs per (instance, config)")
    p.add_argument("--lhs", type=int, default=13, help="label: space-filling configs besides the 3 fixed ones")
    p.add_argument("--tau", type=float, default=3.0, help="train: softmax temperature over gaps, in pp (small = 'best config')")
    p.add_argument("--mode", choices=["critic", "regress"], default="critic",
                   help="train: 'critic' scores (graph, config) pairs (default); 'regress' predicts the 4 penalties directly")
    p.add_argument("--patience", type=int, default=15, help="train: early-stop after this many evaluations (x10 epochs) without gain")
    p.add_argument("--epochs", type=int, default=800)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--val-frac", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--init", default=None, help="train: warm start from a state_dict (e.g. the SQA-trained GNN)")
    p.add_argument("--report-only", action="store_true")
    p.add_argument("--fake", action="store_true", help="offline test with a synthetic solver; sends nothing")
    args = p.parse_args()
    {"probe": stage_probe, "noise": stage_noise, "repeat": stage_repeat, "label": stage_label, "train": stage_train, "validate": stage_validate}[args.stage](args)


if __name__ == "__main__":
    main()
