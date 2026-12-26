#!/usr/bin/env python3
"""Overnight AE test suite: weight sensitivity, GNN vs fixed configs, scale.

Runs in four phases:
  Phase 1  Weight sensitivity in AE Qubo mode (does weight matter at all?)
  Phase 2  GNN-predicted weights vs fixed configs via qubo_builder → AE Qubo
  Phase 3  Repeats on best config for variance estimation
  Phase 4  Scale test N=30

Usage:
  cd /path/to/GNN_QUBO
  ~/qubo-env/bin/python overnight_ae_gnn.py 2>&1 | tee -a experiments/overnight_ae_gnn.log

The AE token is read from ../secret_keys/fixstartsamplify with the same
load_keys() as the other run_*.py scripts (override: --keys PATH, or set
AMPLIFY_AE_TOKEN yourself). Re-running resumes: finished jobs are skipped.

Requirements in one env: amplify, torch, torch_geometric, numpy
If torch_geometric is missing:
  pip install torch-geometric torch-scatter torch-sparse
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import hashlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

# ── Amplify SDK ──
import amplify
from amplify import (AmplifyAEClient, Model, VariableGenerator,
                     ConstraintList, one_hot, less_equal, einsum, solve)

# ── Project imports ──
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from benchmark_ortools import parse_instance, solve_ortools
from src.graph_loader import CVRPInstance
from src.ising_model import IsingCVRP, build_model, capacity_stop_bound
from src.repair import repair_capacity
from run_cloud_tests import load_keys

# ── GNN imports (Phase 2): the exact classes used in training ──
GNN_IMPORT_ERROR = None
try:
    import torch
    from train_rl_mac import PolicyGNN, build_graph      # needs torch_geometric
    HAS_GNN = True
except (ImportError, SystemExit, Exception) as _e:      # train_rl_mac exits if PyG is missing
    HAS_GNN = False
    GNN_IMPORT_ERROR = repr(_e)


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")


# ── Output directory ──
OUT_DIR = ROOT / "experiments" / "overnight_ae_gnn"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ══════════════════════════════════════════════════════════════
#  Helpers (from pilot_ising.py, kept self-contained)
# ══════════════════════════════════════════════════════════════

def make_ae_client(time_ms: int, mode: str = "Qubo") -> AmplifyAEClient:
    """Create AE client; the token is in AMPLIFY_AE_TOKEN (set by load_keys in main)."""
    client = AmplifyAEClient()
    client.parameters.time_limit_ms = timedelta(milliseconds=time_ms)
    client.solver = mode
    client.token = os.environ["AMPLIFY_AE_TOKEN"]
    return client


def repo_instance(entry: dict) -> CVRPInstance:
    customers = entry["customers"]
    return CVRPInstance(graph=None, depot=entry["depot"], customers=customers,
                       demands=dict(zip(customers, entry["demands_list"])),
                       vehicle_capacity=float(entry["vehicle_capacity"]),
                       num_vehicles=entry["num_vehicles"],
                       dist_matrix=np.asarray(entry["dist_matrix"], float),
                       node_list=[entry["depot"], *customers], coords={})


def score_ising(model: IsingCVRP, entry: dict, values: np.ndarray) -> dict:
    """Decode + repair a solution from ising_model."""
    decoded = model.decode(values)
    cvrp = repo_instance(entry)
    fixed = decoded if decoded["feasible"] else repair_capacity(decoded, cvrp)
    routes = [[s[1] + 1 for s in decoded["routes"][k]] for k in range(model.K)]
    repaired_routes = None
    if fixed is decoded:
        repaired_routes = routes
    elif fixed:
        repaired_routes = [[c + 1 for c in fixed["routes"][k]] for k in range(model.K)]
    return {"routes": routes, "repaired_routes": repaired_routes,
            "model_satisfied": decoded["model_satisfied"],
            "raw_feasible": decoded["feasible"],
            "raw_m": decoded["total_distance"] if decoded["feasible"] else None,
            "repaired_m": fixed["total_distance"] if fixed else None}


def load_instances(path: Path, sizes: list[int], limit: int = 0) -> dict[int, list]:
    """Load instances from data/instances/<set>/N<size>.json."""
    result = {}
    for size in sizes:
        f = path / f"N{size}.json"
        if not f.exists():
            print(f"  WARNING: {f} not found, skipping N={size}")
            continue
        rows = json.loads(f.read_text())
        result[size] = rows[:limit] if limit else rows
    return result


def best_val(values):
    values = [v for v in values if v is not None]
    return min(values) if values else None


def log_record(log_file: Path, record: dict):
    with log_file.open("a") as f:
        f.write(json.dumps(record, default=int) + "\n")
        f.flush()


def load_done(log_file: Path) -> set:
    """Load completed job keys for --resume."""
    done = set()
    if log_file.exists():
        for line in log_file.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if "error" not in r:
                done.add((r.get("size"), r.get("instance"), r.get("solver"),
                          r.get("weight"), r.get("capacity_weight")))
    return done


# ══════════════════════════════════════════════════════════════
#  Phase 1: Weight sensitivity in AE Qubo mode
# ══════════════════════════════════════════════════════════════

WEIGHT_GRID = [
    # (weight, capacity_weight) — from prior experiments and GNN output ranges
    (0.3, 0.1),     # very light penalties (GNN sometimes predicts low)
    (0.5, 0.15),    # light
    (1.0, 0.5),     # pilot_ising default
    (1.5, 0.1),     # new_best-inspired (GNN's lambda_visit ~ 1.5)
    (2.0, 0.5),     # aggressive-inspired
    (4.0, 1.0),     # balanced-inspired (heavy penalties)
    (0.1, 0.01),    # extreme light — test floor
    (8.0, 2.0),     # extreme heavy — test ceiling
]


def run_phase1(instances: dict[int, list], time_ms: int = 10000):
    """Phase 1: weight sensitivity sweep on AE Qubo mode."""
    print("\n" + "=" * 70)
    print("  PHASE 1: Weight Sensitivity in AE Qubo Mode")
    print("=" * 70)

    log_file = OUT_DIR / "phase1_weight_sensitivity.jsonl"
    done = load_done(log_file)

    total_jobs = sum(len(rows) for rows in instances.values()) * (len(WEIGHT_GRID) + 1)  # +1 for Constraint
    print(f"  {total_jobs} jobs planned, {len(done)} already done")
    print(f"  Output: {log_file}\n")

    errors_in_a_row = 0
    completed = 0

    for size, rows in sorted(instances.items()):
        for i, entry in enumerate(rows):
            number = entry.get("instance_idx", i)

            # OR-Tools reference
            ortools_m = solve_ortools(parse_instance(entry, number), 2.0).get("total_distance_m")

            # AE Constraint mode (weight=None, AE decides)
            key = (size, number, "ae-constraint", None, None)
            if key not in done:
                try:
                    demands = np.asarray(entry["demands_list"])
                    stops = min(len(demands) // entry["num_vehicles"] + 3,
                                capacity_stop_bound(demands, int(entry["vehicle_capacity"])))
                    model = build_model(entry["dist_matrix"], demands,
                                        entry["vehicle_capacity"], entry["num_vehicles"],
                                        max_stops=stops, weight=None)
                    client = make_ae_client(time_ms, mode="Constraint")
                    t0 = time.perf_counter()
                    result = solve(model.model, client)
                    wall = time.perf_counter() - t0
                    result.filter_solution = False
                    solutions = [score_ising(model, entry, np.asarray(model.x.evaluate(s.values)))
                                 for s in result]
                    record = {
                        "phase": 1, "size": size, "instance": number,
                        "solver": "ae-constraint", "weight": None, "capacity_weight": None,
                        "time_limit_ms": time_ms, "ortools_m": ortools_m,
                        "sent_variables": int(result.intermediate.num_variables),
                        "wall_s": wall, "execution_s": result.execution_time.total_seconds(),
                        "solutions": solutions,
                        "best_raw_m": best_val(s["raw_m"] for s in solutions),
                        "best_repaired_m": best_val(s["repaired_m"] for s in solutions),
                        "utc": now_utc(),
                    }
                    log_record(log_file, record)
                    errors_in_a_row = 0
                    completed += 1
                    gap = ""
                    if ortools_m and record["best_repaired_m"]:
                        gap = f" ({100*(record['best_repaired_m']/ortools_m-1):+.1f}%)"
                    print(f"  N={size} #{number:2d} ae-constraint  repaired={record['best_repaired_m']}{gap}")
                except Exception as e:
                    record = {"phase": 1, "size": size, "instance": number,
                              "solver": "ae-constraint", "error": str(e)[:300],
                              "utc": now_utc()}
                    log_record(log_file, record)
                    errors_in_a_row += 1
                    print(f"  N={size} #{number:2d} ae-constraint  ERROR: {e}")
                    if errors_in_a_row >= 5:
                        print("  STOPPING: 5 errors in a row")
                        return

            # AE Qubo mode with each weight config
            for w, cw in WEIGHT_GRID:
                key = (size, number, "ae-qubo", w, cw)
                if key in done:
                    continue
                try:
                    demands = np.asarray(entry["demands_list"])
                    stops = min(len(demands) // entry["num_vehicles"] + 3,
                                capacity_stop_bound(demands, int(entry["vehicle_capacity"])))
                    model = build_model(entry["dist_matrix"], demands,
                                        entry["vehicle_capacity"], entry["num_vehicles"],
                                        max_stops=stops, weight=w, capacity_weight=cw)
                    client = make_ae_client(time_ms, mode="Qubo")
                    t0 = time.perf_counter()
                    result = solve(model.model, client)
                    wall = time.perf_counter() - t0
                    result.filter_solution = False
                    solutions = [score_ising(model, entry, np.asarray(model.x.evaluate(s.values)))
                                 for s in result]
                    record = {
                        "phase": 1, "size": size, "instance": number,
                        "solver": "ae-qubo", "weight": w, "capacity_weight": cw,
                        "time_limit_ms": time_ms, "ortools_m": ortools_m,
                        "sent_variables": int(result.intermediate.num_variables),
                        "wall_s": wall, "execution_s": result.execution_time.total_seconds(),
                        "solutions": solutions,
                        "best_raw_m": best_val(s["raw_m"] for s in solutions),
                        "best_repaired_m": best_val(s["repaired_m"] for s in solutions),
                        "utc": now_utc(),
                    }
                    log_record(log_file, record)
                    errors_in_a_row = 0
                    completed += 1
                    gap = ""
                    if ortools_m and record["best_repaired_m"]:
                        gap = f" ({100*(record['best_repaired_m']/ortools_m-1):+.1f}%)"
                    print(f"  N={size} #{number:2d} ae-qubo w={w:<4} cw={cw:<4}  "
                          f"repaired={record['best_repaired_m']}{gap}")
                except Exception as e:
                    record = {"phase": 1, "size": size, "instance": number,
                              "solver": "ae-qubo", "weight": w, "capacity_weight": cw,
                              "error": str(e)[:300],
                              "utc": now_utc()}
                    log_record(log_file, record)
                    errors_in_a_row += 1
                    print(f"  N={size} #{number:2d} ae-qubo w={w} cw={cw}  ERROR: {e}")
                    if errors_in_a_row >= 5:
                        print("  STOPPING: 5 errors in a row")
                        return

    print(f"\n  Phase 1 done: {completed} new records → {log_file}")


# ══════════════════════════════════════════════════════════════
#  Phase 2: GNN vs fixed configs via qubo_builder → AE Qubo
# ══════════════════════════════════════════════════════════════

def qubo_to_amplify_model(Q: np.ndarray):
    """x^T Q x as an Amplify Model (Q upper triangular; verified to round-trip
    exactly through the SDK's own QUBO conversion). Returns (model, x, n)."""
    if not np.allclose(Q, np.triu(Q)):
        Q = np.triu(Q + Q.T - np.diag(np.diag(Q)))
    n = Q.shape[0]
    x = VariableGenerator().array("Binary", n)
    return Model(einsum("i,ij,j->", x, Q, x)), x, n


# Fixed configs to compare (same as in train_rl_mac.py)
FIXED_CONFIGS = {
    'new_best': {'lambda_visit': 1.5, 'lambda_slot': 0.3,
                 'lambda_capacity': 0.1, 'dist_scale': 3e-4},
    'aggressive': {'lambda_visit': 2.0, 'lambda_slot': 0.5,
                   'lambda_capacity': 0.15, 'dist_scale': 2e-4},
    'balanced': {'lambda_visit': 4.0, 'lambda_slot': 1.0,
                 'lambda_capacity': 0.3, 'dist_scale': 1e-4},
}


def run_phase2(instances: dict[int, list], time_ms: int = 10000):
    """Phase 2: GNN vs fixed configs via qubo_builder → AE Qubo."""
    print("\n" + "=" * 70)
    print("  PHASE 2: GNN vs Fixed Configs (qubo_builder → AE Qubo)")
    print("=" * 70)

    if not HAS_GNN:
        print("  SKIPPED: cannot import the GNN (torch / torch_geometric / train_rl_mac)")
        print(f"  Reason: {GNN_IMPORT_ERROR}")
        print("  Fix: ~/qubo-env/bin/pip install torch torch-geometric   then re-run with --phases 2")
        return

    # Try to find GNN weights
    gnn_paths = [
        ROOT / ".." / "gnn_qubo_cvrp" / "experiments" / "rl_gnn_center_best.pt",
        ROOT / "experiments" / "rl_gnn_center_best.pt",
        ROOT / ".." / "gnn_qubo_cvrp" / "experiments" / "rl_gnn_best.pt",
        ROOT / "experiments" / "rl_gnn_best.pt",
    ]
    gnn_path = None
    for p in gnn_paths:
        if p.exists():
            gnn_path = p
            break
    if gnn_path is None:
        print("  SKIPPED: no GNN weight file found")
        print(f"  Searched: {[str(p) for p in gnn_paths]}")
        return

    print(f"  Loading GNN from {gnn_path}")
    gnn = PolicyGNN()
    gnn.load_state_dict(torch.load(str(gnn_path), weights_only=True))
    gnn.eval()
    print(f"  GNN loaded ({sum(p.numel() for p in gnn.parameters()):,} params)")

    # Import qubo_builder
    from src.qubo_builder import build_cvrp_qubo

    log_file = OUT_DIR / "phase2_gnn_vs_fixed.jsonl"
    done = load_done(log_file)

    configs_to_test = list(FIXED_CONFIGS.keys()) + ["gnn_rl"]
    total = sum(len(rows) for rows in instances.values()) * len(configs_to_test)
    print(f"  {total} jobs planned, {len(done)} already done")
    print(f"  Configs: {configs_to_test}")
    print(f"  Output: {log_file}\n")

    errors_in_a_row = 0
    completed = 0
    skipped_large = 0

    for size, rows in sorted(instances.items()):
        for i, entry in enumerate(rows):
            number = entry.get("instance_idx", i)

            # OR-Tools reference
            ortools_m = solve_ortools(parse_instance(entry, number), 2.0).get("total_distance_m")

            # Prepare CVRPInstance
            cvrp = repo_instance(entry)
            dm = np.asarray(entry["dist_matrix"], dtype=float)
            N = len(entry["customers"])
            demands = entry["demands_list"]

            # GNN prediction
            gnn_config = None
            try:
                graph_pyg = build_graph(dm, demands, N + 1)
                with torch.no_grad():
                    mean, log_std = gnn(graph_pyg)
                    gnn_config = gnn.to_config(mean.exp().squeeze())
            except Exception as e:
                print(f"  N={size} #{number} GNN forward failed: {e}")

            for config_name in configs_to_test:
                key = (size, number, f"gnn-qubo-{config_name}", None, None)
                if key in done:
                    continue

                if config_name == "gnn_rl" and gnn_config is None:
                    continue

                cfg = gnn_config if config_name == "gnn_rl" else FIXED_CONFIGS[config_name]

                try:
                    # Build QUBO with qubo_builder (not ising_model)
                    qr = build_cvrp_qubo(cvrp, **cfg)
                    Q = qr.Q
                    n_vars = Q.shape[0]

                    # Check AE size limit (8192 for dense on free plan)
                    if n_vars > 8000:
                        skipped_large += 1
                        print(f"  N={size} #{number} {config_name}: {n_vars} vars > 8000, skipped")
                        continue

                    # Convert QUBO matrix to Amplify Model
                    t0 = time.perf_counter()
                    ae_model, x_arr, _ = qubo_to_amplify_model(Q)
                    build_time = time.perf_counter() - t0

                    # Solve with AE Qubo
                    client = make_ae_client(time_ms, mode="Qubo")
                    t0 = time.perf_counter()
                    result = solve(ae_model, client)
                    wall = time.perf_counter() - t0

                    # Decode solutions using qubo_builder's decoder
                    result.filter_solution = False
                    solutions = []
                    for s in result:
                        vals = np.asarray(x_arr.evaluate(s.values))
                        dec = qr.decode_solution(vals)
                        feasible = bool(dec.get("feasible", False))
                        if feasible:
                            fixed_dec = dec
                        else:
                            # None when the conservative repair cannot restore capacity
                            fixed_dec = repair_capacity(dec, cvrp)
                        solutions.append({
                            "raw_feasible": feasible,
                            "exactly_once": bool(dec.get("exactly_once")),
                            "raw_m": dec["total_distance"] if feasible else None,
                            "repaired_m": fixed_dec["total_distance"] if fixed_dec else None,
                        })

                    record = {
                        "phase": 2, "size": size, "instance": number,
                        "solver": f"gnn-qubo-{config_name}",
                        "config": cfg,
                        "qubo_vars": n_vars, "build_s": build_time,
                        "time_limit_ms": time_ms, "ortools_m": ortools_m,
                        "sent_variables": int(result.intermediate.num_variables),
                        "wall_s": wall, "execution_s": result.execution_time.total_seconds(),
                        "solutions": solutions,
                        "best_raw_m": best_val(s["raw_m"] for s in solutions),
                        "best_repaired_m": best_val(s["repaired_m"] for s in solutions),
                        "utc": now_utc(),
                    }
                    log_record(log_file, record)
                    errors_in_a_row = 0
                    completed += 1

                    gap = ""
                    if ortools_m and record["best_repaired_m"]:
                        gap = f" ({100*(record['best_repaired_m']/ortools_m-1):+.1f}%)"
                    print(f"  N={size} #{number:2d} {config_name:12s}  "
                          f"vars={n_vars} repaired={record['best_repaired_m']}{gap}")

                except Exception as e:
                    msg = str(e)[:300]
                    # Scrub token from error messages
                    token = os.environ.get("AMPLIFY_AE_TOKEN", "")
                    if token:
                        msg = msg.replace(token, "***")
                    record = {"phase": 2, "size": size, "instance": number,
                              "solver": f"gnn-qubo-{config_name}", "config": cfg,
                              "error": msg,
                              "utc": now_utc()}
                    log_record(log_file, record)
                    errors_in_a_row += 1
                    print(f"  N={size} #{number:2d} {config_name:12s}  ERROR: {msg}")
                    if errors_in_a_row >= 5:
                        print("  STOPPING: 5 errors in a row")
                        return

    if skipped_large:
        print(f"  Skipped {skipped_large} jobs due to variable count > 8000")
    print(f"\n  Phase 2 done: {completed} new records → {log_file}")


# ══════════════════════════════════════════════════════════════
#  Phase 3: Repeats for variance (best config from Phase 1)
# ══════════════════════════════════════════════════════════════

def run_phase3(instances: dict[int, list], n_repeats: int = 5, time_ms: int = 10000):
    """Phase 3: run the default ae-qubo config multiple times for variance."""
    print("\n" + "=" * 70)
    print(f"  PHASE 3: Variance Estimation ({n_repeats} repeats per instance)")
    print("=" * 70)

    log_file = OUT_DIR / "phase3_repeats.jsonl"
    done3 = set()
    if log_file.exists():
        for line in log_file.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if "error" not in r:
                    done3.add((r["size"], r["instance"], r["repeat"]))
    total = sum(len(rows) for rows in instances.values()) * n_repeats
    print(f"  {total} jobs planned")
    print(f"  Output: {log_file}\n")

    errors_in_a_row = 0
    completed = 0

    for size, rows in sorted(instances.items()):
        for i, entry in enumerate(rows):
            number = entry.get("instance_idx", i)
            ortools_m = solve_ortools(parse_instance(entry, number), 2.0).get("total_distance_m")

            results_m = []
            for rep in range(n_repeats):
                if (size, number, rep) in done3:
                    continue
                try:
                    demands = np.asarray(entry["demands_list"])
                    stops = min(len(demands) // entry["num_vehicles"] + 3,
                                capacity_stop_bound(demands, int(entry["vehicle_capacity"])))
                    model = build_model(entry["dist_matrix"], demands,
                                        entry["vehicle_capacity"], entry["num_vehicles"],
                                        max_stops=stops, weight=1.0, capacity_weight=0.5)
                    client = make_ae_client(time_ms, mode="Qubo")
                    t0 = time.perf_counter()
                    result = solve(model.model, client)
                    wall = time.perf_counter() - t0
                    result.filter_solution = False
                    solutions = [score_ising(model, entry, np.asarray(model.x.evaluate(s.values)))
                                 for s in result]
                    best_rep = best_val(s["repaired_m"] for s in solutions)
                    results_m.append(best_rep)
                    record = {
                        "phase": 3, "size": size, "instance": number, "repeat": rep,
                        "solver": "ae-qubo", "weight": 1.0, "capacity_weight": 0.5,
                        "time_limit_ms": time_ms, "ortools_m": ortools_m,
                        "wall_s": wall, "execution_s": result.execution_time.total_seconds(),
                        "best_repaired_m": best_rep,
                        "best_raw_m": best_val(s["raw_m"] for s in solutions),
                        "utc": now_utc(),
                    }
                    log_record(log_file, record)
                    errors_in_a_row = 0
                    completed += 1

                except Exception as e:
                    record = {"phase": 3, "size": size, "instance": number, "repeat": rep,
                              "solver": "ae-qubo", "error": str(e)[:300],
                              "utc": now_utc()}
                    log_record(log_file, record)
                    errors_in_a_row += 1
                    if errors_in_a_row >= 5:
                        print("  STOPPING: 5 errors in a row")
                        return

            vals = [v for v in results_m if v is not None]
            if vals:
                mn, mx = min(vals), max(vals)
                spread = 100 * (mx - mn) / mn if mn > 0 else 0
                print(f"  N={size} #{number:2d}  min={mn:.0f}  max={mx:.0f}  spread={spread:.1f}%  "
                      f"({len(vals)}/{n_repeats} feasible)")
            else:
                print(f"  N={size} #{number:2d}  no feasible solution in {n_repeats} repeats")

    print(f"\n  Phase 3 done: {completed} new records → {log_file}")


# ══════════════════════════════════════════════════════════════
#  Phase 4: Scale test N=30
# ══════════════════════════════════════════════════════════════

def run_phase4(time_ms: int = 10000):
    """Phase 4: test ae-qubo and ae-constraint at N=30."""
    print("\n" + "=" * 70)
    print("  PHASE 4: Scale Test (N=30)")
    print("=" * 70)

    instances = load_instances(ROOT / "data/instances/center4km_scaling", [30], limit=5)
    if not instances:
        print("  SKIPPED: no N=30 instances")
        return

    log_file = OUT_DIR / "phase4_scale.jsonl"
    done4 = set()
    if log_file.exists():
        for line in log_file.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if "error" not in r:
                    done4.add((r["instance"], r["solver"]))
    rows = instances[30]
    total = len(rows) * 2  # ae-qubo + ae-constraint
    print(f"  {total} jobs planned")
    print(f"  Output: {log_file}\n")

    errors_in_a_row = 0
    completed = 0

    for i, entry in enumerate(rows):
        number = entry.get("instance_idx", i)

        for solver_name, mode, weight in [("ae-constraint", "Constraint", None),
                                           ("ae-qubo", "Qubo", 1.0)]:
            if (number, solver_name) in done4:
                continue
            try:
                demands = np.asarray(entry["demands_list"])
                stops = min(len(demands) // entry["num_vehicles"] + 3,
                            capacity_stop_bound(demands, int(entry["vehicle_capacity"])))
                model = build_model(entry["dist_matrix"], demands,
                                    entry["vehicle_capacity"], entry["num_vehicles"],
                                    max_stops=stops, weight=weight, capacity_weight=0.5)
                client = make_ae_client(time_ms, mode=mode)
                t0 = time.perf_counter()
                result = solve(model.model, client)
                wall = time.perf_counter() - t0
                result.filter_solution = False
                solutions = [score_ising(model, entry, np.asarray(model.x.evaluate(s.values)))
                             for s in result]
                record = {
                    "phase": 4, "size": 30, "instance": number,
                    "solver": solver_name, "weight": weight, "capacity_weight": 0.5,
                    "time_limit_ms": time_ms,
                    "sent_variables": int(result.intermediate.num_variables),
                    "wall_s": wall, "execution_s": result.execution_time.total_seconds(),
                    "solutions": solutions,
                    "best_raw_m": best_val(s["raw_m"] for s in solutions),
                    "best_repaired_m": best_val(s["repaired_m"] for s in solutions),
                    "utc": now_utc(),
                }
                log_record(log_file, record)
                errors_in_a_row = 0
                completed += 1
                print(f"  N=30 #{number:2d} {solver_name:16s}  "
                      f"vars={record['sent_variables']}  repaired={record['best_repaired_m']}")

            except Exception as e:
                msg = str(e)[:300]
                token = os.environ.get("AMPLIFY_AE_TOKEN", "")
                if token:
                    msg = msg.replace(token, "***")
                record = {"phase": 4, "size": 30, "instance": number,
                          "solver": solver_name, "error": msg,
                          "utc": now_utc()}
                log_record(log_file, record)
                errors_in_a_row += 1
                print(f"  N=30 #{number:2d} {solver_name:16s}  ERROR: {msg}")
                if errors_in_a_row >= 5:
                    print("  STOPPING: 5 errors in a row")
                    return

    print(f"\n  Phase 4 done: {completed} new records → {log_file}")


# ══════════════════════════════════════════════════════════════
#  Summary
# ══════════════════════════════════════════════════════════════

def print_summary():
    """Print summary of all phases."""
    print("\n" + "=" * 70)
    print("  SUMMARY")
    print("=" * 70)

    for phase_file in sorted(OUT_DIR.glob("phase*.jsonl")):
        records = [json.loads(line) for line in phase_file.read_text().splitlines() if line.strip()]
        ok = [r for r in records if "error" not in r]
        errors = len(records) - len(ok)

        print(f"\n  {phase_file.name}: {len(ok)} ok, {errors} errors")

        if "phase1" in phase_file.name:
            # Group by (solver, weight, capacity_weight)
            groups = {}
            for r in ok:
                key = (r.get("solver"), r.get("weight"), r.get("capacity_weight"))
                groups.setdefault(key, []).append(r)

            print(f"  {'Config':<30s} {'N':>3s} {'Feas':>6s} {'Avg gap':>10s}")
            print("  " + "-" * 55)
            for (solver, w, cw), recs in sorted(groups.items(), key=lambda kv: str(kv[0])):
                feasible = [r for r in recs if r.get("best_repaired_m") is not None]
                gaps = [100 * (r["best_repaired_m"] / r["ortools_m"] - 1)
                        for r in feasible if r.get("ortools_m")]
                label = f"{solver} w={w} cw={cw}"
                avg_gap = f"{np.mean(gaps):.1f}%" if gaps else "-"
                print(f"  {label:<30s} {len(recs):3d} {len(feasible):3d}/{len(recs):<3d} {avg_gap:>10s}")

        elif "phase2" in phase_file.name:
            groups = {}
            for r in ok:
                config_name = r.get("solver", "").replace("gnn-qubo-", "")
                groups.setdefault(config_name, []).append(r)

            print(f"  {'Config':<14s} {'N':>3s} {'Feas':>6s} {'Avg gap':>10s}")
            print("  " + "-" * 40)
            for name, recs in sorted(groups.items()):
                feasible = [r for r in recs if r.get("best_repaired_m") is not None]
                gaps = [100 * (r["best_repaired_m"] / r["ortools_m"] - 1)
                        for r in feasible if r.get("ortools_m")]
                avg_gap = f"{np.mean(gaps):.1f}%" if gaps else "-"
                print(f"  {name:<14s} {len(recs):3d} {len(feasible):3d}/{len(recs):<3d} {avg_gap:>10s}")

        elif "phase3" in phase_file.name:
            groups = {}
            for r in ok:
                key = (r.get("size"), r.get("instance"))
                groups.setdefault(key, []).append(r)
            spreads = []
            for (size, inst), recs in sorted(groups.items()):
                vals = [r["best_repaired_m"] for r in recs if r.get("best_repaired_m") is not None]
                if len(vals) >= 2:
                    spread = 100 * (max(vals) - min(vals)) / min(vals)
                    spreads.append(spread)
            if spreads:
                print(f"  Avg spread: {np.mean(spreads):.1f}%  "
                      f"Max: {max(spreads):.1f}%  "
                      f"({len(spreads)} instances)")

    print(f"\n  Results in: {OUT_DIR}")
    print("  " + "=" * 70)


# ══════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phases", nargs="+", type=int, default=[1, 2, 3, 4],
                        help="which phases to run (default: all)")
    parser.add_argument("--time-ms", type=int, default=10000,
                        help="AE time limit per job in ms (default: 10000)")
    parser.add_argument("--limit", type=int, default=5,
                        help="instances per size in phases 1,3 (default: 5)")
    parser.add_argument("--limit2", type=int, default=0,
                        help="instances per size in phase 2 (default: all)")
    parser.add_argument("--repeats", type=int, default=5,
                        help="repeats per instance in phase 3 (default: 5)")
    parser.add_argument("--keys", default=str(ROOT.parent / "secret_keys" / "fixstartsamplify"),
                        help="key file (same format as for run_cloud_tests.py)")
    args = parser.parse_args()

    print(f"Overnight AE + GNN Test Suite")
    print(f"  Date: {datetime.now():%Y-%m-%d %H:%M}")
    print(f"  Phases: {args.phases}")
    print(f"  Time limit: {args.time_ms} ms")
    print(f"  Amplify SDK: {amplify.__version__}")
    print(f"  GNN available: {HAS_GNN}")
    print(f"  Output: {OUT_DIR}")

    # Token: from the key file (same parser as the other run_*.py scripts); an
    # AMPLIFY_AE_TOKEN already in the environment is used if the file has no AE key.
    found = load_keys(Path(args.keys).expanduser()) if Path(args.keys).expanduser().is_file() else []
    print(f"  Keys found in file: {', '.join(found) or 'none'}")
    if not os.environ.get("AMPLIFY_AE_TOKEN"):
        raise SystemExit("No AE token: put it in the key file (AE/... line) or export AMPLIFY_AE_TOKEN")

    # Estimate job counts
    instances_p1 = load_instances(ROOT / "data/instances/center4km_holdout",
                                  [10, 15, 20], limit=args.limit)
    n_p1 = sum(len(r) for r in instances_p1.values()) * (len(WEIGHT_GRID) + 1)
    n_p2 = sum(len(r) for r in (load_instances(ROOT / "data/instances/center4km_holdout",
                                                [10, 15, 20], limit=args.limit2) or {}).values()) * 4
    instances_p3 = load_instances(ROOT / "data/instances/center4km_holdout",
                                  [10], limit=args.limit)
    n_p3 = sum(len(r) for r in instances_p3.values()) * args.repeats
    n_p4 = 10  # 5 instances × 2 solvers

    total = sum(n for p, n in [(1, n_p1), (2, n_p2), (3, n_p3), (4, n_p4)] if p in args.phases)
    est_min = total * args.time_ms / 60000
    print(f"\n  Estimated: {total} AE jobs ≈ {est_min:.0f} min of solver time")
    print(f"  (wall time will be ~{est_min * 1.5:.0f} min with overhead)\n")

    # Preflight: one 1-second AE job, so a bad token / setup fails in seconds, not after the queue.
    preflight_entry = next(iter(instances_p1.values()))[0]
    try:
        demands = np.asarray(preflight_entry["demands_list"])
        stops = min(len(demands) // preflight_entry["num_vehicles"] + 3,
                    capacity_stop_bound(demands, int(preflight_entry["vehicle_capacity"])))
        pm = build_model(preflight_entry["dist_matrix"], demands, preflight_entry["vehicle_capacity"],
                         preflight_entry["num_vehicles"], max_stops=stops, weight=None)
        pr = solve(pm.model, make_ae_client(1000, mode="Constraint"))
        print(f"  Preflight OK: AE answered, {len(pr)} solution(s)\n")
    except Exception as e:
        msg = str(e)[:300].replace(os.environ["AMPLIFY_AE_TOKEN"], "***")
        raise SystemExit(f"Preflight failed, nothing else was run: {msg}")

    t_start = time.perf_counter()

    if 1 in args.phases:
        run_phase1(instances_p1, args.time_ms)

    if 2 in args.phases:
        # Phase 2: GNN vs fixed configs on N=10,15,20 (a few hundred variables, far below AE's 8k)
        instances_p2 = load_instances(ROOT / "data/instances/center4km_holdout",
                                      [10, 15, 20], limit=args.limit2)
        run_phase2(instances_p2, args.time_ms)

    if 3 in args.phases:
        run_phase3(instances_p3, n_repeats=args.repeats, time_ms=args.time_ms)

    if 4 in args.phases:
        run_phase4(args.time_ms)

    elapsed = time.perf_counter() - t_start
    print(f"\n  Total wall time: {elapsed / 60:.1f} min")

    print_summary()


if __name__ == "__main__":
    main()
