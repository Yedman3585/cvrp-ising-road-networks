#!/usr/bin/env python3
"""Scaling experiment: Amplify AE and Toshiba SQBM+ against classical solvers at N = 30, 50, 70.

    python run_scaling.py --check       # offline: builds every size, sends nothing
    python run_scaling.py               # tune SQBM+ weights, run the experiment, print the table
    python run_scaling.py --summary     # only rebuild the table from the logs

Step 1 picks the two SQBM+ penalty weights on separate tuning instances (AE needs no
tuning: in Constraint mode it sets its own weights). Step 2 solves the test instances
with AE, SQBM+ and OR-Tools at 2 s and 10 s. Reference solutions of HGS (PyVRP) are
stored next to the instances. Finished jobs are skipped, so after an interruption the
same command simply continues. Logs: experiments/ising_pilot/scaling/.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np

from run_cloud_tests import load_keys

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "experiments/ising_pilot/scaling"
TEST = ROOT / "data/instances/center4km_scaling"
TUNING = ROOT / "data/instances/center4km_tuning"
GRID = list(product((0.5, 1.0, 2.0), (0.1, 0.5, 2.0)))     # (one-hot weight, capacity weight)
DEFAULT = (1.0, 0.5)
TIMES_MS = (2000, 10000)
TUNE_MS = 2000
TUNE_SIZES = (30, 50)
TOLERANCE = 1e-4                                            # "reaches the best known": within 0.01 %


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def references(folder: Path) -> dict:
    """{(size, instance): {variant: record}} from the stored HGS runs."""
    table: dict = {}
    for record in read_jsonl(folder / "reference_hgs.jsonl"):
        table.setdefault((record["size"], record["instance"]), {})[record["variant"]] = record
    if not table:
        raise SystemExit(f"missing reference solutions: {folder / 'reference_hgs.jsonl'}")
    return table


def hgs_best(variants: dict) -> float:
    return min(r["length_m"] for r in variants.values() if r["feasible"])


def pilot(options: list) -> None:
    import pilot_ising
    saved = sys.argv
    sys.argv = ["pilot_ising.py", *map(str, options)]
    try:
        pilot_ising.main()
    finally:
        sys.argv = saved


# ------------------------------------------------------------------ step 1: SQBM+ weights
def tune(args) -> tuple[float, float]:
    chosen_file = OUT / "selected_weights.json"
    if chosen_file.is_file():
        chosen = json.loads(chosen_file.read_text())
        print(f"SQBM+ weights already chosen: one-hot {chosen['weight']}, capacity {chosen['capacity_weight']}")
        return chosen["weight"], chosen["capacity_weight"]
    log = OUT / "tuning.jsonl"
    wanted = {(size, instance) for size in TUNE_SIZES for instance in range(args.tune_limit)}

    def finished() -> dict:
        return {(r["weight"], r["capacity_weight"], r["size"], r["instance"]): r
                for r in read_jsonl(log) if "error" not in r}

    for attempt in (1, 2):                                    # the second pass retries failed jobs
        for weight, capacity_weight in GRID:
            done = finished()
            if all((weight, capacity_weight, *pair) in done for pair in wanted):
                continue
            print(f"\n--- tuning SQBM+ (pass {attempt}): one-hot weight {weight}, capacity weight {capacity_weight}")
            pilot(["--solvers", "sqbm", "--sizes", *TUNE_SIZES, "--instances", TUNING, "--limit", args.tune_limit,
                   "--time-ms", TUNE_MS, "--weight", weight, "--capacity-weight", capacity_weight,
                   "--sqbm-maxout", args.maxout, "--ortools-s", 0, "--out", log, "--resume"])
    refs, latest = references(TUNING), finished()
    # compare all pairs on the same instances; a size that always fails drops out for everyone
    common = {pair for pair in wanted if all((*weights, *pair) in latest for weights in GRID)}
    if not common:
        errors = [r["error"] for r in read_jsonl(log) if "error" in r]
        raise SystemExit("tuning could not finish; run the same command again later\n"
                         + (f"last error: {errors[-1][:300]}" if errors else ""))
    if common != wanted:
        print(f"warning: weights are chosen on {len(common)} of {len(wanted)} tuning instances "
              f"(sizes {sorted({size for size, _ in common})}); the others failed")
    ranking = []
    for weight, capacity_weight in GRID:
        rows = [latest[(weight, capacity_weight, *pair)] for pair in sorted(common)]
        gaps = [100 * (r["best_repaired_m"] / hgs_best(refs[(r["size"], r["instance"])]) - 1)
                for r in rows if r["best_repaired_m"] is not None]
        ranking.append({"weight": weight, "capacity_weight": capacity_weight, "feasible": len(gaps),
                        "jobs": len(rows), "mean_gap_pct": float(np.mean(gaps)) if gaps else None})
    ranking.sort(key=lambda c: (-c["feasible"], c["mean_gap_pct"] if c["feasible"] else 0.0))
    print("\n one-hot  capacity  feasible  mean gap to HGS")
    for c in ranking:
        gap = "-" if c["mean_gap_pct"] is None else f"{c['mean_gap_pct']:.1f}%"
        print(f"{c['weight']:8}  {c['capacity_weight']:8}  {c['feasible']:>4}/{c['jobs']:<3}  {gap:>10}")
    best = ranking[0]
    if best["feasible"] == 0:
        best = {"weight": DEFAULT[0], "capacity_weight": DEFAULT[1], "feasible": 0}
        print("no weight pair gave a feasible solution; keeping the default pair")
    elif best["weight"] in (min(g[0] for g in GRID), max(g[0] for g in GRID)) or best["capacity_weight"] in (min(g[1] for g in GRID), max(g[1] for g in GRID)):
        print("note: the best pair lies on the edge of the grid")
    chosen_file.write_text(json.dumps({"weight": best["weight"], "capacity_weight": best["capacity_weight"],
                                       "ranking": ranking}, indent=2))
    print(f"chosen: one-hot {best['weight']}, capacity {best['capacity_weight']}")
    return best["weight"], best["capacity_weight"]


# ------------------------------------------------------------------ summary
def check_routes(entry: dict, routes: list[list[int]]) -> float:
    """Independent check of a solution on the original data; returns its length in metres."""
    demands = entry["demands_list"]
    assert sorted(c for r in routes for c in r) == list(range(1, len(demands) + 1)), "customers"
    assert len(routes) <= entry["num_vehicles"], "vehicles"
    assert all(sum(demands[c - 1] for c in r) <= entry["vehicle_capacity"] for r in routes), "capacity"
    D = entry["dist_matrix"]
    return float(sum(D[a][b] for r in routes if r for a, b in zip([0, *r], [*r, 0])))


def summary() -> None:
    refs = references(TEST)
    entries = {}
    for size in sorted({size for size, _ in refs}):
        for entry in json.loads((TEST / f"N{size}.json").read_text()):
            entries[(size, entry["instance_idx"])] = entry

    latest, failures = {}, {}
    for time_ms in TIMES_MS:
        for r in read_jsonl(OUT / f"scaling_{time_ms}ms.jsonl"):
            key = (r["size"], time_ms, r["solver"], r["instance"])
            if "error" in r:
                failures[key] = r["error"]
            else:
                latest[key] = r
    if not latest:
        print("no finished jobs yet in", OUT)
        for key, error in list(failures.items())[:5]:
            print(" ", key, error[:200])
        return

    best = {key: hgs_best(variants) for key, variants in refs.items()}
    results, checked = {}, 0
    for (size, time_ms, solver, instance), r in latest.items():
        entry = entries[(size, instance)]
        lengths = []
        for s in r["solutions"]:
            if s.get("repaired_routes"):
                length = check_routes(entry, s["repaired_routes"])
                assert abs(length - s["repaired_m"]) < 1e-3, "stored length does not match the routes"
                lengths.append(length)
                checked += 1
        name = {"ae": "Amplify AE", "sqbm": "SQBM+"}[solver]
        results[(size, time_ms, name, instance)] = {
            "length": min(lengths) if lengths else None, "raw": r["best_raw_m"] is not None,
            "response_s": r.get("response_s"), "solutions": len(r["solutions"])}
        if r.get("ortools_s") and abs(r["ortools_s"] - time_ms / 1000) < 1e-9:
            results[(size, time_ms, "OR-Tools", instance)] = {"length": r["ortools_m"], "raw": r["ortools_m"] is not None}
        matched = refs[(size, instance)].get(f"matched_{time_ms // 1000}s")
        if matched:
            results[(size, time_ms, "HGS (cloud CPU)", instance)] = {
                "length": matched["length_m"], "raw": matched["feasible"]}
    beaten = []
    for (size, time_ms, name, instance), r in results.items():
        if r["length"] is not None and r["length"] < best[(size, instance)] * (1 - TOLERANCE):
            beaten.append((size, instance, name, time_ms, r["length"], best[(size, instance)]))
            best[(size, instance)] = r["length"]

    detail = [{"N": size, "time_s": time_ms // 1000, "method": name, "instance": instance,
               "length_m": r["length"], "best_known_m": best[(size, instance)],
               "gap_pct": None if r["length"] is None else 100 * (r["length"] / best[(size, instance)] - 1),
               "raw_feasible": r["raw"], "solutions": r.get("solutions"), "response_s": r.get("response_s")}
              for (size, time_ms, name, instance), r in sorted(results.items())]
    rows = []
    groups = sorted({(d["N"], d["time_s"]) for d in detail})
    for size, seconds in groups:
        group = [d for d in detail if (d["N"], d["time_s"]) == (size, seconds)]
        names = [n for n in ("Amplify AE", "SQBM+", "OR-Tools", "HGS (cloud CPU)")
                 if any(d["method"] == n for d in group)]
        solved = [{d["instance"] for d in group if d["method"] == n and d["length_m"] is not None} for n in names]
        common = set.intersection(*solved) if solved else set()
        for name in names:
            mine = [d for d in group if d["method"] == name]
            gaps = [d["gap_pct"] for d in mine if d["gap_pct"] is not None]
            shared = [d["gap_pct"] for d in mine if d["instance"] in common]
            response = [d["response_s"] for d in mine if d["response_s"] is not None]
            rows.append({"N": size, "time_s": seconds, "method": name, "instances": len(mine),
                         "raw_feasible": sum(d["raw_feasible"] for d in mine), "feasible": len(gaps),
                         "at_best_known": sum(g <= 100 * TOLERANCE for g in gaps),
                         "mean_gap_pct": round(float(np.mean(gaps)), 3) if gaps else None,
                         "max_gap_pct": round(float(max(gaps)), 3) if gaps else None,
                         "common_instances": len(common),
                         "mean_gap_common_pct": round(float(np.mean(shared)), 3) if shared else None,
                         "median_response_s": round(float(np.median(response)), 1) if response else None})
    for filename, table in (("scaling_summary.csv", rows), ("scaling_per_instance.csv", detail)):
        with (OUT / filename).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)

    print("\n  N  time  method             raw-feas.  feasible  at best  mean gap   max gap  common gap  response")
    show = lambda v, unit="%": "-" if v is None else f"{v:.2f}{unit}"
    for r in rows:
        print(f"{r['N']:3d} {r['time_s']:3d} s  {r['method']:17s} {r['raw_feasible']:>4}/{r['instances']:<4} "
              f"{r['feasible']:>4}/{r['instances']:<4} {r['at_best_known']:>6}  {show(r['mean_gap_pct']):>8}  "
              f"{show(r['max_gap_pct']):>8}  {show(r['mean_gap_common_pct']):>10}  "
              f"{'-' if r['median_response_s'] is None else str(r['median_response_s']) + ' s':>8}")
    print("\ngaps are to the best known length per instance (HGS long run, or better if anything beat it);")
    print("'common gap' uses only the instances every method in that group solved")
    print(f"{checked} annealer solutions re-checked on the original data")
    for size in sorted({size for size, _ in refs}):
        costs = [100 * (v["long_T"]["length_m"] / v["long"]["length_m"] - 1) for (n, _), v in refs.items()
                 if n == size and v.get("long_T", {}).get("feasible")]
        if costs:
            print(f"N={size}: the model's limit of T stops per vehicle costs HGS itself {np.mean(costs):.2f}% "
                  f"on average (max {max(costs):.2f}%, {sum(c > 100 * TOLERANCE for c in costs)} of {len(costs)} instances)")
    for item in beaten:
        print("improved on the stored best known: N=%d #%d by %s (%d ms): %.0f < %.0f m" % item)
    unresolved = [k for k in failures if k not in latest]
    if unresolved:
        print(f"{len(unresolved)} jobs have only failed so far, e.g. {unresolved[0]}: {failures[unresolved[0]][:200]}")
    print("tables:", OUT / "scaling_summary.csv")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    p.add_argument("--keys", default=str(ROOT.parent / "secret_keys" / "fixstartsamplify"))
    p.add_argument("--check", action="store_true", help="offline: build and convert only")
    p.add_argument("--summary", action="store_true", help="only rebuild the table from the logs")
    p.add_argument("--sizes", nargs="+", type=int, default=[30, 50, 70])
    p.add_argument("--maxout", type=int, default=100, help="solutions SQBM+ may return per job")
    p.add_argument("--tune-limit", type=int, default=2, help="tuning instances per size")
    args = p.parse_args()
    if args.summary:
        summary()
        return
    found = load_keys(Path(args.keys).expanduser())
    print("keys found:", ", ".join(found) or "none")
    if args.check:
        references(TEST), references(TUNING)
        pilot(["--solvers", "ae", "sqbm", "--sizes", *args.sizes, "--instances", TEST,
               "--sqbm-maxout", args.maxout, "--dry-run"])
        print("offline check passed; nothing was sent")
        return
    missing = {"AMPLIFY_AE_TOKEN", "SQBM_TOKEN"} - set(found)
    if missing:
        raise SystemExit("no key of this type in the file: " + ", ".join(sorted(missing)))
    OUT.mkdir(parents=True, exist_ok=True)
    tuning_jobs = len(GRID) * len(TUNE_SIZES) * args.tune_limit
    test_jobs = 8 * len(args.sizes) * 2 * len(TIMES_MS)
    print(f"{tuning_jobs} tuning jobs + {test_jobs} test jobs; expect roughly 30-45 minutes")
    weight, capacity_weight = tune(args)
    for time_ms in TIMES_MS:
        print(f"\n=== test instances, {time_ms / 1000:g} s per solver")
        pilot(["--solvers", "ae", "sqbm", "--sizes", *args.sizes, "--instances", TEST, "--time-ms", time_ms,
               "--ortools-s", time_ms / 1000, "--weight", weight, "--capacity-weight", capacity_weight,
               "--sqbm-maxout", args.maxout, "--out", OUT / f"scaling_{time_ms}ms.jsonl", "--resume"])
    summary()


if __name__ == "__main__":
    main()
