#!/usr/bin/env python3
"""Pilot: Amplify AE and Toshiba SQBM+ on the native-constraint CVRP model.

Tokens are read from environment variables only and are never written anywhere:
    export AMPLIFY_AE_TOKEN=...        export SQBM_TOKEN=...      (SQBM_URL if you have one)

    python pilot_ising.py --dry-run                      # nothing is sent, no token needed
    python pilot_ising.py --solvers sqa                  # local baseline, no token needed
    python pilot_ising.py --solvers ae ae-qubo sqbm --limit 2 --time-ms 1000    # first contact
    python pilot_ising.py --solvers sqa ae ae-qubo sqbm --sizes 10 15 20 --time-ms 5000

Solvers: ae (Amplify AE, Constraint mode), ae-qubo, sqbm (SQBM+ Qubo), sqbm-qplib
(SQBM+ with native linear constraints; availability depends on your plan), sqa (local).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

import amplify
from amplify import AmplifyAEClient, ToshibaSQBM2Client, solve

from benchmark_ortools import parse_instance, solve_ortools
from src.graph_loader import CVRPInstance
from src.ising_model import IsingCVRP, build_model, capacity_stop_bound
from src.repair import repair_capacity

ROOT = Path(__file__).resolve().parent
CLOUD = {"ae": ("AMPLIFY_AE_TOKEN", "Constraint"), "ae-qubo": ("AMPLIFY_AE_TOKEN", "Qubo"),
         "sqbm": ("SQBM_TOKEN", "Qubo"), "sqbm-qplib": ("SQBM_TOKEN", "Qplib")}


def make_client(name: str, time_ms: int, token: str | None, maxout: int = 0):
    mode = CLOUD[name][1]
    if name.startswith("ae"):
        client = AmplifyAEClient()
        client.parameters.time_limit_ms = timedelta(milliseconds=time_ms)
    else:
        client = ToshibaSQBM2Client()
        client.parameters.timeout = timedelta(milliseconds=time_ms)
        if maxout:                                  # return several candidates, as AE does
            client.parameters.maxout = maxout
        if os.environ.get("SQBM_URL"):
            client.url = os.environ["SQBM_URL"]
    client.solver = mode
    if token:
        client.token = token
    return client


def model_for(entry: dict, name: str, weight: float, capacity_weight: float) -> IsingCVRP:
    demands = np.asarray(entry["demands_list"])
    stops = min(len(demands) // entry["num_vehicles"] + 3,
                capacity_stop_bound(demands, int(entry["vehicle_capacity"])))
    # AE builds its own weights in Constraint mode; every other path uses ours.
    return build_model(entry["dist_matrix"], demands, entry["vehicle_capacity"], entry["num_vehicles"],
                       max_stops=stops, weight=None if name == "ae" else weight,
                       capacity_weight=capacity_weight)


def repo_instance(entry: dict) -> CVRPInstance:
    customers = entry["customers"]
    return CVRPInstance(graph=None, depot=entry["depot"], customers=customers,
                        demands=dict(zip(customers, entry["demands_list"])),
                        vehicle_capacity=float(entry["vehicle_capacity"]), num_vehicles=entry["num_vehicles"],
                        dist_matrix=np.asarray(entry["dist_matrix"], float),
                        node_list=[entry["depot"], *customers], coords={})


def score(model: IsingCVRP, entry: dict, values: np.ndarray) -> dict:
    decoded = model.decode(values)
    fixed = decoded if decoded["feasible"] else repair_capacity(decoded, repo_instance(entry))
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


def run_local_sqa(model: IsingCVRP, entry: dict, args) -> tuple[list[dict], dict]:
    from src.solvers.sqa_fast import sqa_solve_fast
    Q, _ = model.to_qubo()
    Q = Q * args.sqa_scale                      # same QUBO, temperatures relatively lower
    solutions = []
    started = time.perf_counter()
    for run in range(args.runs):
        x = sqa_solve_fast(Q, n_sweeps=args.sweeps, n_trotter=4, T_init=0.5, T_final=0.1,
                           seed=1000 * entry.get("instance_idx", 0) + run).best_x
        solutions.append(score(model, entry, np.asarray(x)[:model.num_logical]))
    meta = {"sent_variables": int(Q.shape[0]), "wall_s": time.perf_counter() - started,
            "qubo_sha256": hashlib.sha256(Q.tobytes()).hexdigest()[:16],
            "sweeps": args.sweeps, "runs": args.runs, "sqa_scale": args.sqa_scale}
    return solutions, meta


def run_cloud(model: IsingCVRP, entry: dict, name: str, args, token: str) -> tuple[list[dict], dict]:
    client = make_client(name, args.time_ms, token, args.sqbm_maxout)
    started = time.perf_counter()
    result = solve(model.model, client)
    wall = time.perf_counter() - started
    result.filter_solution = False                    # keep constraint-violating samples too
    solutions = []
    for s in result:
        item = score(model, entry, np.asarray(model.x.evaluate(s.values)))
        try:                                          # when the solver found this sample (Amplify SDK: Solution.time); None if not reported
            item["found_at_s"] = s.time.total_seconds()
        except Exception:
            item["found_at_s"] = None
        solutions.append(item)
    meta = {"sent_variables": int(result.intermediate.num_variables), "wall_s": wall,
            "execution_s": result.execution_time.total_seconds(),
            "response_s": result.response_time.total_seconds(), "time_limit_ms": args.time_ms}
    return solutions, meta


def dry_run(model: IsingCVRP, name: str, args) -> str:
    if name == "sqa":
        return f"{model.to_qubo()[0].shape[0]} variables (local QUBO)"
    if name == "sqbm-qplib":
        return "needs the server to report its capabilities; not checked offline"
    converted = solve(model.model, make_client(name, args.time_ms, None, args.sqbm_maxout), dry_run=True)
    return f"{converted.intermediate.num_variables} variables sent"


def best(values):
    values = [v for v in values if v is not None]
    return min(values) if values else None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--solvers", nargs="+", default=["sqa"], choices=["sqa", *CLOUD])
    p.add_argument("--sizes", nargs="+", type=int, default=[10])
    p.add_argument("--instances", default=str(ROOT / "data/instances/center4km_holdout"))
    p.add_argument("--limit", type=int, default=0, help="first N instances of each size (0 = all)")
    p.add_argument("--time-ms", type=int, default=2000, help="cloud time limit per job")
    p.add_argument("--weight", type=float, default=1.0, help="one-hot weight for every QUBO-based path")
    p.add_argument("--capacity-weight", type=float, default=0.5,
                   help="QUBO paths: penalty of exceeding a vehicle by one average demand")
    p.add_argument("--sweeps", type=int, default=3000)
    p.add_argument("--runs", type=int, default=5, help="local SQA runs per instance")
    p.add_argument("--sqa-scale", type=float, default=2.0, help="local SQA only: QUBO multiplier (inverse temperature)")
    p.add_argument("--ortools-s", type=float, default=2.0, help="OR-Tools time limit per instance; 0 = skip")
    p.add_argument("--sqbm-maxout", type=int, default=0, help="solutions SQBM+ may return per job (0 = its default)")
    p.add_argument("--resume", action="store_true", help="skip jobs that already succeeded in the --out log")
    p.add_argument("--max-errors", type=int, default=4, help="stop after this many failed jobs in a row (0 = never)")
    p.add_argument("--out", default="")
    p.add_argument("--dry-run", action="store_true", help="build and convert only; send nothing")
    args = p.parse_args()
    if args.dry_run and args.solvers == ["sqa"]:
        args.solvers = ["sqa", "ae", "ae-qubo", "sqbm"]

    sets = {}
    for size in args.sizes:
        rows = json.loads((Path(args.instances) / f"N{size}.json").read_text())
        sets[size] = rows[:args.limit] if args.limit else rows

    if args.dry_run:
        for size, rows in sets.items():
            for name in args.solvers:
                model = model_for(rows[0], name, args.weight, args.capacity_weight)
                print(f"N={size} K={model.K} T={model.T} {name:11s} {dry_run(model, name, args)}")
        return

    tokens = {}
    for name in args.solvers:
        if name in CLOUD:
            tokens[name] = os.environ.get(CLOUD[name][0])
            if not tokens[name]:
                raise SystemExit(f"{name}: set the environment variable {CLOUD[name][0]}")
    jobs = sum(len(r) for r in sets.values()) * len([s for s in args.solvers if s in CLOUD])
    if jobs:
        print(f"{jobs} cloud jobs, {args.time_ms} ms each (about {jobs * args.time_ms / 60000:.1f} min of solver time)")

    out = Path(args.out or ROOT / f"experiments/ising_pilot/{datetime.now():%Y%m%d_%H%M%S}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    def job_key(r):
        local = r["solver"] == "sqa"
        return (r["size"], r["instance"], r["solver"], None if local else r.get("time_limit_ms"),
                r.get("weight"), r.get("capacity_weight"))

    done = set()
    if args.resume and out.exists():
        done = {job_key(r) for r in map(json.loads, filter(str.strip, out.read_text().splitlines()))
                if "error" not in r}
    failed_in_a_row = 0
    table: dict[tuple[int, str], list[dict]] = {}
    with out.open("a") as log:
        for size, rows in sets.items():
            for i, entry in enumerate(rows):
                number = entry.get("instance_idx", i)
                todo = [name for name in args.solvers if job_key(
                    {"size": size, "instance": number, "solver": name, "time_limit_ms": args.time_ms,
                     "weight": None if name == "ae" else args.weight,
                     "capacity_weight": None if name == "ae" else args.capacity_weight}) not in done]
                if not todo:
                    continue
                reference = None                    # OR-Tools may find nothing within the limit
                if args.ortools_s > 0:
                    reference = solve_ortools(parse_instance(entry, i), args.ortools_s).get("total_distance_m")
                for name in todo:
                    record = {"size": size, "instance": number, "solver": name,
                              "amplify": amplify.__version__, "ortools_m": reference, "ortools_s": args.ortools_s,
                              "time_limit_ms": args.time_ms, "sqbm_maxout": args.sqbm_maxout,
                              "weight": None if name == "ae" else args.weight,
                              "capacity_weight": None if name == "ae" else args.capacity_weight,
                              "utc": datetime.utcnow().isoformat(timespec="seconds")}
                    try:
                        model = model_for(entry, name, args.weight, args.capacity_weight)
                        record["T"] = model.T
                        if name == "sqa":
                            solutions, meta = run_local_sqa(model, entry, args)
                        else:
                            solutions, meta = run_cloud(model, entry, name, args, tokens[name])
                        raw = best(s["raw_m"] for s in solutions)
                        repaired = best(s["repaired_m"] for s in solutions)
                        record.update(meta, solutions=solutions, best_raw_m=raw, best_repaired_m=repaired)
                    except Exception as error:  # keep the campaign going; never log a token
                        message = f"{type(error).__name__}: {error}"
                        for token in filter(None, tokens.values()):
                            message = message.replace(token, "***")
                        record["error"] = message[:500]
                    log.write(json.dumps(record, default=int) + "\n")
                    log.flush()
                    table.setdefault((size, name), []).append(record)
                    def shown(value):
                        if value is None:
                            return "none"
                        return f"{value:.0f} m" if reference is None else f"{100 * (value / reference - 1):.1f}%"
                    status = record.get("error") or "raw {} | repaired {} | sent {}".format(
                        shown(record["best_raw_m"]), shown(record["best_repaired_m"]), record["sent_variables"])
                    print(f"N={size} #{i} {name:11s} {status}", flush=True)
                    failed_in_a_row = failed_in_a_row + 1 if "error" in record else 0
                    if args.max_errors and failed_in_a_row >= args.max_errors:
                        raise SystemExit(f"stopped: {failed_in_a_row} jobs failed in a row; log: {out}\n"
                                         "fix the cause and run the same command again")

    if args.ortools_s <= 0:                           # no reference here: the caller summarises the log
        print("log:", out)
        return
    if not table:
        print("nothing left to do for", out)
        return
    print("\n  N  solver       errors  raw-feasible  raw gap  repaired-feasible  repaired gap")
    for (size, name), records in table.items():
        ok = [r for r in records if "error" not in r]
        cells = []
        for key in ("best_raw_m", "best_repaired_m"):
            feasible = [r for r in ok if r[key] is not None]
            gaps = [100 * (r[key] / r["ortools_m"] - 1) for r in feasible if r["ortools_m"]]
            cells.append((f"{len(feasible)}/{len(records)}", f"{np.mean(gaps):.1f}%" if gaps else "-"))
        print(f"{size:3d}  {name:11s} {len(records) - len(ok):6d}  {cells[0][0]:>12s}  {cells[0][1]:>7s}  "
              f"{cells[1][0]:>17s}  {cells[1][1]:>12s}")
    print(f"\ngaps are against OR-Tools ({args.ortools_s} s) and averaged over feasible instances only")
    print("log:", out)


if __name__ == "__main__":
    main()
