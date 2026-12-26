"""Classical reference solutions with HGS (PyVRP) for instances too large to solve exactly.

For every instance it records
    long        a long run without a stop limit (the best-known candidate)
    long_T      a long run restricted to T stops per vehicle, as in the Ising model
    matched_Xs  a run with the same time limit as the Ising machines

    python reference_hgs.py --dir data/instances/center4km_scaling --sizes 30 50 70

Needs `pip install pyvrp`. Routes are re-checked and re-measured on the original
floating-point distance matrix before anything is written.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from pyvrp import Model
from pyvrp.stop import MaxRuntime

ROOT = Path(__file__).resolve().parent
UNIT = 10  # PyVRP works with integers: distances in decimetres


def stop_limit(demands: list[int], capacity: int, vehicles: int) -> int:
    """Positions per vehicle (T) used by pilot_ising.model_for."""
    by_capacity = int((np.cumsum(np.sort(demands)) <= capacity).sum())
    return min(len(demands) // vehicles + 3, by_capacity)


def solve(entry: dict, seconds: float, max_stops: int | None, seed: int) -> dict:
    D = np.asarray(entry["dist_matrix"], float)
    demands = [int(d) for d in entry["demands_list"]]
    capacity, vehicles, n = int(entry["vehicle_capacity"]), int(entry["num_vehicles"]), len(demands)
    model = Model()
    places = [model.add_location(0.0, 0.0) for _ in range(n + 1)]
    model.add_depot(places[0])
    for node, demand in enumerate(demands, 1):
        model.add_client(places[node], delivery=[demand, 1])  # second dimension counts stops
    model.add_vehicle_type(num_available=vehicles, capacity=[capacity, max_stops or n])
    for i in range(n + 1):
        for j in range(n + 1):
            if i != j:
                model.add_edge(places[i], places[j], distance=int(round(D[i, j] * UNIT)))
    result = model.solve(stop=MaxRuntime(seconds), seed=seed, display=False)
    routes = [[int(str(a)[1:]) + 1 for a in route if str(a).startswith("C")] for route in result.best.routes()]
    feasible = bool(result.best.is_feasible())
    if feasible:
        assert sorted(c for r in routes for c in r) == list(range(1, n + 1))
        assert len(routes) <= vehicles
        assert all(sum(demands[c - 1] for c in r) <= capacity and len(r) <= (max_stops or n) for r in routes)
    length = float(sum(D[a, b] for r in routes for a, b in zip([0, *r], [*r, 0])))
    return {"feasible": feasible, "length_m": length if feasible else None, "routes": routes,
            "longest_route_stops": max(map(len, routes)), "seconds": seconds, "max_stops": max_stops, "seed": seed}


def job(task: tuple) -> dict:
    size, entry, variant, seconds, limited, seed = task
    T = stop_limit(entry["demands_list"], entry["vehicle_capacity"], entry["num_vehicles"])
    record = solve(entry, seconds, T if limited else None, seed)
    return {"size": size, "instance": entry["instance_idx"], "variant": variant, "T": T,
            "pyvrp": importlib.metadata.version("pyvrp"), "machine": platform.machine(), **record}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", required=True)
    p.add_argument("--sizes", nargs="+", type=int, required=True)
    p.add_argument("--long-s", type=float, default=15.0)
    p.add_argument("--matched-s", nargs="*", type=float, default=[2.0, 10.0])
    p.add_argument("--no-limited", action="store_true", help="skip the long run with T stops")
    p.add_argument("--workers", type=int, default=2, help="parallel processes for the long runs only")
    p.add_argument("--out", required=True)
    p.add_argument("--append", action="store_true", help="add to --out instead of replacing it (run one size at a time)")
    args = p.parse_args()

    long_tasks, timed_tasks = [], []
    for size in args.sizes:
        for entry in json.loads((Path(args.dir) / f"N{size}.json").read_text()):
            long_tasks.append((size, entry, "long", args.long_s, False, 1))
            if not args.no_limited:
                long_tasks.append((size, entry, "long_T", args.long_s, True, 2))
            for seconds in args.matched_s:
                timed_tasks.append((size, entry, f"matched_{seconds:g}s", seconds, False, 3))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a" if args.append else "w") as log:
        def write(record):
            log.write(json.dumps(record) + "\n")
            log.flush()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for record in pool.map(job, long_tasks):
                write(record)
        print(f"long runs done: {len(long_tasks)}", flush=True)
        for task in timed_tasks:                     # one at a time, so timings are not shared
            write(job(task))
        print(f"time-matched runs done: {len(timed_tasks)}", flush=True)
    print("saved:", out)


if __name__ == "__main__":
    main()
