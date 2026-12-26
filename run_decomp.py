#!/usr/bin/env python3
"""Decomposition for the large scenes (N = 200 and 500): Fixstars Amplify AE and Toshiba SQBM+ on sub-problems that fit the free plan.

The direct CVRP-QUBO of pilot_ising.py needs 70 700 bits at N = 200 and 439 250 at N = 500, the free plan allows 8 000 (AE, dense) /
16 000 (sparse), and N = 70 (7 668 bits) is the largest direct model that was sent. So the large instance is cut into pieces, and every piece
is an ordinary CVRP of about 30 customers (AE: 0.5 % gap at N = 30 and 10 s, see README 3.2) that goes to the machine with exactly the same
model, weights, time limit and repair as the main experiment (pilot_ising.model_for / run_cloud; SQBM+ weights 0.5 / 0.1, maxout 100).

    Phase 1  partition   customers sorted by polar angle around the depot (road graph coordinates), cut into P = round(N / PART) pieces of
                         equal size; each piece (+ depot, distances = the road-metre matrix restricted to it) is one cloud job.
                         The best feasible candidate of each job (after the repair of the main experiment) is kept; the union is a solution.
    Phase 2  refine      ITERS times: take a random route and its nearest routes (by medoid, road metres) until about PART customers,
                         re-solve those customers as a CVRP on the machine, and keep the result only if it is shorter and the vehicle limit
                         still holds.  One cloud job per step.  This is the usual route-based decomposition (POPMUSIC-style).

CONTROL: the same pipeline with HGS or OR-Tools as the sub-solver (same sub-problems, same time per job, same refine rule). Differences between the
machine and the control are then the effect of the sub-solver and nothing else. The monolithic references are the 60 s HGS / OR-Tools runs
of route_viewer/classic_routes.py large.

    ~/qubo-env/bin/python run_decomp.py plan                                   # jobs, solver time, bits per job; sends nothing
    ~/qubo-env/bin/python run_decomp.py check                                  # offline: builds every sub-problem model and converts it, sends nothing
    caffeinate -i ~/qubo-env/bin/python -u run_decomp.py run --go --phase partition   # phase 1 for AE and SQBM+, all cities (~1.3 h)
    caffeinate -i ~/qubo-env/bin/python -u run_decomp.py run --go --phase refine      # phase 2 (~1.3 h); resumes
    ~/qubo-env/bin/python run_decomp.py summary                                # table + experiments/cities_cvrp/decomp_summary.csv

Logs: experiments/cities_cvrp/<city>/decomp/<solver>_N<N>.jsonl (one line per cloud job, resumable, never contains a token).
After an interruption run the same command again: finished jobs are skipped (the refine steps are replayed from the log).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CITIES = ("almaty", "newyork", "london", "tokyo")
SIZES = (200, 500)
CAPACITY = 60
PART = 30                                    # customers per sub-problem (AE direct model: ~1.5k bits)
PART_EXTRA = 6                               # a refine piece may exceed PART by this much
WEIGHTS = (0.5, 0.1)                         # SQBM+ one-hot / capacity weight of the main (fixed-weight) variant
SQBM_MAXOUT = 100
BIT_LIMIT = 8000                             # AE, fully connected, free plan
OVERHEAD_S = 15.0                            # queueing + transfer + local repair per cloud job (main run: 24 s wall for a 10 s job at N = 30)
CLOUD = {"ae": "AMPLIFY_AE_TOKEN", "sqbm": "SQBM_TOKEN"}
CLASSIC = ("hgs", "ortools")
NAMES = {"ae": "Amplify AE", "sqbm": "SQBM+", "hgs": "HGS", "ortools": "OR-Tools"}


# ------------------------------------------------------------------ data
def inst_dir(city: str) -> Path:
    return ROOT / "data" / "instances" / f"{city}4km_large"


def log_path(city: str, size: int, solver: str, fake: bool = False) -> Path:
    return ROOT / "experiments" / "cities_cvrp" / city / ("decomp_fake" if fake else "decomp") / f"{solver}_N{size}.jsonl"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.is_file() else []


class Scene:
    """One large instance: matrix, demands, polar angles of the customers around the depot."""

    def __init__(self, city: str, size: int):
        self.city, self.size = city, size
        self.entry = json.loads((inst_dir(city) / f"N{size}.json").read_text())[0]
        self.D = np.asarray(self.entry["dist_matrix"], float)
        self.demands = [int(d) for d in self.entry["demands_list"]]
        self.capacity = int(self.entry["vehicle_capacity"])
        self.vehicles = int(self.entry["num_vehicles"])
        nodes = np.asarray(json.loads((inst_dir(city) / f"coords_N{size}.json").read_text())["nodes"], float)
        assert len(nodes) == size + 1 == len(self.D)
        k = math.cos(math.radians(nodes[0, 1]))
        self.angle = np.arctan2(nodes[1:, 1] - nodes[0, 1], (nodes[1:, 0] - nodes[0, 0]) * k)   # customers 1..N

    def length(self, routes) -> float:
        return float(sum(self.D[a, b] for r in routes for a, b in zip([0, *r], [*r, 0])))

    def check(self, routes) -> float:
        """Independent check on the original data: every customer once, capacity, vehicle limit. Returns metres."""
        assert sorted(c for r in routes for c in r) == list(range(1, self.size + 1)), "customers"
        assert len(routes) <= self.vehicles, "vehicles"
        assert all(sum(self.demands[c - 1] for c in r) <= self.capacity for r in routes), "capacity"
        return self.length(routes)


def stop_bound(demands, capacity) -> int:
    return int((np.cumsum(np.sort(demands)) <= capacity).sum())


def sub_vehicles(demands) -> int:
    return max(math.ceil(len(demands) / 4), math.ceil(sum(demands) / CAPACITY) + 1)      # protocol: K = ceil(n / 4), never below the demand bound


def qubo_bits(demands) -> int:
    n, K = len(demands), sub_vehicles(demands)
    T = min(n // K + 3, stop_bound(demands, CAPACITY))                                   # = pilot_ising.model_for
    return K * T * (n + 1) + K * T


def sub_entry(scene: Scene, ids: list[int]) -> dict:
    nodes = [0, *ids]
    demands = [scene.demands[i - 1] for i in ids]
    return {"instance_idx": 0, "n_customers": len(ids), "num_vehicles": sub_vehicles(demands), "vehicle_capacity": scene.capacity,
            "depot": "0", "customers": [str(i) for i in ids], "demands_list": demands,
            "dist_matrix": scene.D[np.ix_(nodes, nodes)].tolist()}


def check_sub(sub: dict, routes) -> float | None:
    """Length of a sub-solution (local node numbers 1..n) or None if it is not feasible."""
    n = len(sub["demands_list"])
    routes = [r for r in routes if r]
    if sorted(c for r in routes for c in r) != list(range(1, n + 1)) or len(routes) > sub["num_vehicles"]:
        return None
    if any(sum(sub["demands_list"][c - 1] for c in r) > sub["vehicle_capacity"] for r in routes):
        return None
    D = sub["dist_matrix"]
    return float(sum(D[a][b] for r in routes for a, b in zip([0, *r], [*r, 0])))


# ------------------------------------------------------------------ pieces
def partition(scene: Scene, part: int) -> list[list[int]]:
    """Polar-angle sweep: cut the circle of customers at its largest empty angle, then into P pieces of equal size."""
    order = np.argsort(scene.angle)
    a = scene.angle[order]
    gaps = np.diff(np.append(a, a[0] + 2 * math.pi))
    start = (int(np.argmax(gaps)) + 1) % len(a)
    order = np.roll(order, -start)
    pieces = np.array_split(order, max(1, round(scene.size / part)))
    return [sorted(int(i) + 1 for i in piece) for piece in pieces]


def medoid(scene: Scene, route) -> int:
    d = scene.D[np.ix_(route, route)].sum(axis=1)
    return route[int(np.argmin(d))]


def pick_routes(scene: Scene, routes, rng: random.Random, part: int) -> list[int]:
    """A random route plus its nearest routes (by medoid, road metres) until about `part` customers."""
    med = [medoid(scene, r) for r in routes]
    seed = rng.randrange(len(routes))
    order = sorted(range(len(routes)), key=lambda i: scene.D[med[seed], med[i]])
    chosen, count = [], 0
    for i in order:
        if chosen and count + len(routes[i]) > part + PART_EXTRA:
            continue
        chosen.append(i)
        count += len(routes[i])
        if count >= part and len(chosen) >= 2:
            break
    return chosen


# ------------------------------------------------------------------ sub-solvers
def solve_classic(sub: dict, name: str, seconds: float, seed: int):
    if name == "hgs":
        from reference_hgs import solve
        r = solve(sub, seconds, None, seed)
        return r["routes"] if r["feasible"] else None
    from benchmark_ortools import parse_instance, solve_ortools
    r = solve_ortools(parse_instance(sub, 0), seconds)
    if r.get("status") != "feasible":
        return None
    return [[x for x in route["nodes"] if x != 0] for route in r["routes"]]


def solve_sub(sub: dict, solver: str, seconds: float, tokens: dict, seed: int, fake: bool = False) -> dict:
    """Best feasible solution of one sub-problem. Returns routes in local numbering (or None) and what the job cost."""
    started = time.perf_counter()
    out = {"solver": solver, "seconds": seconds}
    if solver in CLASSIC or fake:
        routes = solve_classic(sub, solver if solver in CLASSIC else "ortools", 1.0 if fake else seconds, seed)
        out.update(candidates=1 if routes else 0, feasible_candidates=1 if routes else 0, sent_variables=None)
        best = [r for r in (routes or []) if r] or None
    else:
        import pilot_ising as pi
        ns = argparse.Namespace(time_ms=int(round(seconds * 1000)), sqbm_maxout=SQBM_MAXOUT)
        model = pi.model_for(sub, solver, WEIGHTS[0], WEIGHTS[1])
        solutions, meta = pi.run_cloud(model, sub, solver, ns, tokens[solver])
        best, best_len, feasible = None, None, 0
        for s in solutions:                                         # same rule as the main experiment: shortest checked repaired candidate
            if s.get("repaired_routes"):
                length = check_sub(sub, s["repaired_routes"])
                if length is not None:
                    feasible += 1
                    if best_len is None or length < best_len:
                        best, best_len = [r for r in s["repaired_routes"] if r], length
        out.update(candidates=len(solutions), feasible_candidates=feasible, sent_variables=meta["sent_variables"],
                   execution_s=meta["execution_s"], response_s=meta["response_s"], T=model.T, K=model.K,
                   raw_feasible=sum(bool(s["raw_feasible"]) for s in solutions))
    out["wall_s"] = time.perf_counter() - started
    out["routes_local"] = best
    out["length_m"] = check_sub(sub, best) if best else None
    return out


# ------------------------------------------------------------------ one (city, size, solver)
def to_global(ids, routes):
    return [[ids[c - 1] for c in r] for r in routes if r]            # a machine may leave vehicles unused: empty routes are dropped


def state_of(scene: Scene, records: list[dict], parts):
    """Current solution replayed from the log: (routes or None, refine records done, partition records by part)."""
    done = {r["part"]: r for r in records if r.get("phase") == "partition" and "error" not in r}
    refine = sorted((r for r in records if r.get("phase") == "refine" and "error" not in r), key=lambda r: r["iter"])
    routes = None
    if len(done) == len(parts):
        routes = [r for i in range(len(parts)) for r in done[i]["routes_global"] if r]
        scene.check(routes)
    iters = 0
    for r in refine:
        if r["iter"] != iters or routes is None:
            break
        routes = [x for x in r["routes_after"] if x]
        iters += 1
    return routes, iters, done


def run_one(scene: Scene, solver: str, args, tokens: dict) -> None:
    path = log_path(scene.city, scene.size, solver, args.fake)
    path.parent.mkdir(parents=True, exist_ok=True)
    parts = partition(scene, args.part)
    iters_total = args.iters if args.iters else len(parts)
    records = read_jsonl(path)
    routes, iters_done, done = state_of(scene, records, parts)
    label = f"{scene.city} N={scene.size} {solver}"
    failed = 0

    def write(rec):
        with path.open("a") as log:
            log.write(json.dumps(rec, default=int) + "\n")

    def stamp(rec):
        rec.update(utc=datetime.now(timezone.utc).replace(tzinfo=None).isoformat(timespec="seconds"), solver=solver, fake=bool(args.fake))
        return rec

    def guarded(job):
        nonlocal failed
        try:
            rec = job()
            failed = 0
            return rec
        except Exception as error:                                   # keep the campaign going; never log a token
            message = f"{type(error).__name__}: {error}"
            for token in filter(None, tokens.values()):
                message = message.replace(token, "***")
            failed += 1
            return {"error": message[:500]}

    # ---- phase 1
    for i, ids in enumerate(parts):
        if i in done:
            continue
        def job():
            sub = sub_entry(scene, ids)
            r = solve_sub(sub, solver, args.seconds, tokens, seed=3 + i, fake=args.fake)
            fallback = False
            if r["routes_local"] is None:                            # the machine returned nothing feasible: classical fallback, flagged
                alt = solve_classic(sub, "ortools", 2.0, 3)
                r["routes_local"], r["length_m"], fallback = alt, check_sub(sub, alt) if alt else None, True
            assert r["routes_local"], "no feasible solution of the sub-problem"
            return {"phase": "partition", "part": i, "n": len(ids), "ids": ids, "fallback": fallback, "bits": qubo_bits(sub["demands_list"]),
                    "routes_global": to_global(ids, r.pop("routes_local")), **r}
        rec = stamp(guarded(job))
        rec.setdefault("phase", "partition"); rec.setdefault("part", i)
        write(rec)
        print(f"{label} partition {i + 1}/{len(parts)}: " + (rec.get("error") or f"{rec['n']} customers, {len(rec['routes_global'])} routes, "
              f"{rec['length_m'] / 1000:.2f} km, {rec['feasible_candidates']}/{rec['candidates']} feasible, wall {rec['wall_s']:.1f} s"
              + (" [classical fallback]" if rec["fallback"] else "")), flush=True)
        if "error" not in rec:
            done[i] = rec
        elif failed >= args.max_errors:
            raise SystemExit(f"stopped: {failed} jobs failed in a row ({path}). Fix the cause or wait for the quota, run the same command again.")
    routes, iters_done, done = state_of(scene, read_jsonl(path), parts)
    if routes is None:
        raise SystemExit(f"{label}: phase 1 is not complete; run the same command again")
    if args.phase == "partition":
        print(f"{label}: partition {scene.check(routes) / 1000:.2f} km, {len(routes)} vehicles", flush=True)
        return

    # ---- phase 2
    for it in range(iters_done, iters_total):
        rng = random.Random(f"{scene.city}-{scene.size}-{it}")
        chosen = pick_routes(scene, routes, rng, args.part)
        ids = sorted(c for i in chosen for c in routes[i])
        old_len = scene.length([routes[i] for i in chosen])
        def job():
            sub = sub_entry(scene, ids)
            r = solve_sub(sub, solver, args.seconds, tokens, seed=100 + it, fake=args.fake)
            new_routes = to_global(ids, r.pop("routes_local")) if r["routes_local"] else None
            keep = [routes[i] for i in range(len(routes)) if i not in set(chosen)]
            accepted = bool(new_routes) and len(keep) + len(new_routes) <= scene.vehicles and r["length_m"] < old_len - 1e-6
            after = keep + new_routes if accepted else routes
            scene.check(after)
            return {"phase": "refine", "iter": it, "n": len(ids), "routes_replaced": len(chosen), "ids": ids, "old_length_m": old_len,
                    "new_length_m": r["length_m"], "accepted": accepted, "bits": qubo_bits(sub["demands_list"]),
                    "length_after_m": scene.length(after), "vehicles_after": len(after), "routes_after": after, **r}
        rec = stamp(guarded(job))
        rec.setdefault("phase", "refine"); rec.setdefault("iter", it)
        write(rec)
        if "error" in rec:
            print(f"{label} refine {it + 1}/{iters_total}: {rec['error']}", flush=True)
            if failed >= args.max_errors:
                raise SystemExit(f"stopped: {failed} jobs failed in a row ({path}). Fix the cause or wait for the quota, run the same command again.")
            continue
        routes = [x for x in rec["routes_after"] if x]
        new = "none" if rec["new_length_m"] is None else f"{rec['new_length_m'] / 1000:.2f}"
        print(f"{label} refine {it + 1}/{iters_total}: {rec['n']} customers, {rec['old_length_m'] / 1000:.2f} -> {new} km, "
              f"{'ACCEPTED' if rec['accepted'] else 'kept'}; total {rec['length_after_m'] / 1000:.2f} km, {rec['vehicles_after']} vehicles", flush=True)
    print(f"{label}: done, {scene.check(routes) / 1000:.2f} km", flush=True)


# ------------------------------------------------------------------ commands
def jobs_of(args, size: int) -> tuple[int, int]:
    parts = max(1, round(size / args.part))
    return parts, (args.iters or parts)


def plan(args) -> None:
    cloud = [s for s in args.solvers if s in CLOUD]
    total_jobs = 0
    for size in args.sizes:
        parts, iters = jobs_of(args, size)
        per_phase = {"partition": parts, "refine": iters, "all": parts + iters}[args.phase]
        n = per_phase * len(args.city) * len(cloud)
        total_jobs += n
        print(f"N = {size}: {parts} pieces of ~{round(size / parts)} customers, {iters} refine steps; phase '{args.phase}': "
              f"{per_phase} jobs per city and solver -> {n} cloud jobs")
    solver_s = total_jobs * args.seconds
    print(f"\n{total_jobs} cloud jobs ({', '.join(cloud)}), {args.seconds:g} s each: {solver_s / 60:.0f} min of solver time requested "
          f"(check it against what your Fixstars plan still allows), about {(solver_s + total_jobs * OVERHEAD_S) / 3600:.1f} h wall time")
    if args.solvers and set(args.solvers) & set(CLASSIC):
        print("classical control: runs on this machine, no cloud quota")


def check(args) -> None:
    """Offline: build every sub-problem of every scene, convert it for both machines, send nothing."""
    import pilot_ising as pi
    ns = argparse.Namespace(time_ms=int(args.seconds * 1000), sqbm_maxout=SQBM_MAXOUT)
    worst = 0
    for city in args.city:
        for size in args.sizes:
            scene = Scene(city, size)
            parts = partition(scene, args.part)
            sizes = [len(p) for p in parts]
            assert sorted(c for p in parts for c in p) == list(range(1, size + 1))
            bits = []
            for ids in parts:
                sub = sub_entry(scene, ids)
                for name in ("ae", "sqbm"):
                    model = pi.model_for(sub, name, WEIGHTS[0], WEIGHTS[1])
                    text = pi.dry_run(model, name, ns)
                    sent = int(text.split()[0])
                    assert sent <= BIT_LIMIT, f"{city} N={size} {name}: {sent} bits"
                    worst = max(worst, sent)
                bits.append(qubo_bits(sub["demands_list"]))
            print(f"{city:8s} N={size}: {len(parts)} pieces of {min(sizes)}-{max(sizes)} customers, K = "
                  f"{min(sub_vehicles([scene.demands[i - 1] for i in p]) for p in parts)}-{max(sub_vehicles([scene.demands[i - 1] for i in p]) for p in parts)}, "
                  f"{min(bits)}-{max(bits)} bits (formula); the SDK conversion is within {BIT_LIMIT}", flush=True)
    print(f"largest converted model: {worst} bits (limit {BIT_LIMIT}); nothing was sent")


def run(args) -> None:
    plan(args)
    tokens = {}
    need = [s for s in args.solvers if s in CLOUD]
    if need and not args.fake:
        if not args.go:
            print("\nnothing sent: add --go to start")
            return
        from run_cloud_tests import load_keys
        found = load_keys(Path(args.keys).expanduser())
        print("keys found:", ", ".join(found) or "none")
        missing = [CLOUD[s] for s in need if CLOUD[s] not in found]
        if missing:
            raise SystemExit("no key of this type in the file: " + ", ".join(missing))
        tokens = {s: os.environ[CLOUD[s]] for s in need}
    for size in args.sizes:                                        # smaller scenes first: an interruption leaves whole scenes done
        for city in args.city:
            scene = Scene(city, size)
            for solver in args.solvers:
                print(f"\n=== {city} N={size} {NAMES[solver]}", flush=True)
                run_one(scene, solver, args, tokens)


def final_state(city: str, size: int, solver: str, fake: bool = False):
    """(partition routes, final routes, records) from the log; None where a phase is missing. Used by summary and the viewer builder."""
    scene = Scene(city, size)
    parts = partition(scene, PART)
    records = read_jsonl(log_path(city, size, solver, fake))
    done = {r["part"]: r for r in records if r.get("phase") == "partition" and "error" not in r}
    first = [r for i in range(len(parts)) for r in done[i]["routes_global"] if r] if len(done) == len(parts) else None
    last = first
    for r in sorted((r for r in records if r.get("phase") == "refine" and "error" not in r), key=lambda r: r["iter"]):
        last = [x for x in r["routes_after"] if x]
    return scene, first, last, records


def summary(args) -> None:
    rows = []
    for city in args.city:
        large = {(r["size"], r["method"]): r for r in read_jsonl(ROOT / "experiments" / "cities_cvrp" / city / "viewer_routes" / "large.jsonl")}
        for size in args.sizes:
            best = min((r["length_m"] for (s, _), r in large.items() if s == size), default=None)
            for solver in args.solvers:
                if not log_path(city, size, solver, args.fake).is_file():
                    continue
                scene, first, last, records = final_state(city, size, solver, args.fake)
                ok = [r for r in records if "error" not in r]
                refine = [r for r in ok if r["phase"] == "refine"]
                part = [r for r in ok if r["phase"] == "partition"]
                row = {"city": city, "N": size, "solver": NAMES[solver], "partition_jobs": len(part), "refine_jobs": len(refine),
                       "accepted": sum(bool(r["accepted"]) for r in refine), "fallbacks": sum(bool(r["fallback"]) for r in part),
                       "solver_seconds": sum(r["seconds"] for r in ok),
                       "partition_km": scene.check(first) / 1000 if first else None, "partition_vehicles": len(first) if first else None,
                       "final_km": scene.check(last) / 1000 if last else None, "final_vehicles": len(last) if last else None,
                       "best_monolithic_km": best / 1000 if best else None,
                       "hgs60_km": large[(size, "hgs")]["length_m"] / 1000 if (size, "hgs") in large else None,
                       "ortools60_km": large[(size, "ortools")]["length_m"] / 1000 if (size, "ortools") in large else None}
                for key in ("partition", "final"):
                    row[f"{key}_gap_pct"] = 100 * (row[f"{key}_km"] * 1000 / best - 1) if row[f"{key}_km"] and best else None
                rows.append(row)
    if not rows:
        print("no logs yet")
        return
    out = ROOT / "experiments" / "cities_cvrp" / ("decomp_summary_fake.csv" if args.fake else "decomp_summary.csv")
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    f = lambda v, d=1: "-" if v is None else f"{v:.{d}f}"
    print("\ncity      N    solver      jobs(p+r) accepted fallbk  solver s  partition km (gap%, veh)   final km (gap%, veh)    HGS60 km  OR-Tools60 km")
    for r in rows:
        print(f"{r['city']:9s} {r['N']:3d}  {r['solver']:10s} {r['partition_jobs']:3d}+{r['refine_jobs']:<3d}  {r['accepted']:6d} {r['fallbacks']:6d}  "
              f"{r['solver_seconds']:8.0f}  {f(r['partition_km'], 2):>8s} ({f(r['partition_gap_pct'])}, {r['partition_vehicles']})  "
              f"{f(r['final_km'], 2):>8s} ({f(r['final_gap_pct'])}, {r['final_vehicles']})  {f(r['hgs60_km'], 2):>8s}  {f(r['ortools60_km'], 2):>8s}")
    print(f"\ngap = against the shorter of the two monolithic 60 s runs (HGS, OR-Tools) of that scene. saved: {out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    p.add_argument("command", choices=["plan", "check", "run", "summary"])
    p.add_argument("--city", nargs="+", default=list(CITIES))
    p.add_argument("--sizes", nargs="+", type=int, default=list(SIZES))
    p.add_argument("--solvers", nargs="+", default=["ae", "sqbm"], choices=[*CLOUD, *CLASSIC])
    p.add_argument("--part", type=int, default=PART, help="customers per sub-problem")
    p.add_argument("--seconds", type=float, default=10.0, help="time limit of every sub-problem job")
    p.add_argument("--iters", type=int, default=0, help="refine steps per scene (0 = as many as there are pieces)")
    p.add_argument("--phase", choices=["partition", "refine", "all"], default="all")
    p.add_argument("--keys", default=str(ROOT.parent / "secret_keys" / "fixstartsamplify"))
    p.add_argument("--max-errors", type=int, default=3, help="stop after this many failed jobs in a row")
    p.add_argument("--go", action="store_true", help="really send cloud jobs")
    p.add_argument("--fake", action="store_true", help="test mode: every sub-problem is solved by OR-Tools for 1 s, nothing is sent; logs go to decomp_fake/")
    args = p.parse_args()
    {"plan": plan, "check": check, "run": run, "summary": summary}[args.command](args)


if __name__ == "__main__":
    main()
