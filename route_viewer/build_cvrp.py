#!/usr/bin/env python3
"""Data for the second viewer page (cvrp.html): plain CVRP, N = 20..70 plus two large classical scenes, with time limits.

    python route_viewer/build_cvrp.py            # reads logs and instances, writes route_viewer/data/streets_<city>.json, data/cvrp/*.json

What goes into a scene (city, N, instance):
    AE, SQBM+   best re-checked repaired solution of the logged run: 10 s from the main experiment
                (experiments/cities_cvrp/<city>/fixed_w0.5_c0.1/scaling_10000ms.jsonl), 1 / 2 / 5 s from the anytime runs
                (experiments/cities_cvrp/<city>/anytime/anytime_<T>ms.jsonl). The rule is the one the summary tables use:
                the shortest of the candidate solutions after repair, its length re-measured on the stored distance matrix.
    OR-Tools    re-run that keeps the routes (experiments/cities_cvrp/<city>/viewer_routes/classic_routes.jsonl).
    HGS         10 s: the stored 'matched_10s' reference; 1 / 2 / 5 s: re-run (classic_routes.jsonl).
    large       N = 200 and 500, one instance per city, HGS and OR-Tools at 60 s (viewer_routes/large.jsonl), no annealer.
    decomposition  large scenes only: sector partition + local refine (run_decomp.py), four solvers (ae, sqbm, hgs, ortools); one solution per
                complete stage (partition, refined), seconds = summed sub-problem limits; logs in experiments/cities_cvrp/<city>/decomp/.

Routes are stored as customer sequences plus the street segments they drive (signed segment ids of data/streets_<city>.json), so the
street geometry is stored once per city. Every leg is checked: the sum of its segment lengths must equal the distance in the instance.
Also writes experiments/cities_cvrp/route_coverage.csv: street kilometres touched by each stored solution.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import networkx as nx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from reference_hgs import stop_limit                      # noqa: E402
from run_scaling import check_routes                      # noqa: E402
import run_decomp as rd                                   # noqa: E402

DATA = Path(__file__).resolve().parent / "data"
CITIES = ("almaty", "newyork", "london", "tokyo")
SIZES = (20, 30, 50, 70)
LARGE = (200, 500)
LIMIT = 8
ANYTIME_MS = (1000, 2000, 5000)
WEIGHTS = (0.5, 0.1)
Q = 1e5                                                    # coordinates are stored in 1e-5 degrees (about 1 m)


def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.is_file() else []


def graph_file(city):
    return ROOT / ("almaty_graph_data/almaty_center_4km.graphml" if city == "almaty" else f"city_graph_data/{city}_center_4km.graphml")


def wkt_points(text):
    return [[float(x) for x in part.strip().split()[:2]] for part in text[text.index("(") + 1:text.rindex(")")].split(",")]


class Streets:
    """Road graph of one city: directed shortest paths and an undirected segment table."""

    def __init__(self, city):
        raw = nx.read_graphml(graph_file(city))
        self.xy = {n: (float(d["x"]), float(d["y"])) for n, d in raw.nodes(data=True)}
        self.graph = nx.DiGraph()
        seglen, geometry, origin = {}, {}, {}
        for u, v, d in raw.edges(data=True):
            w = float(d["length"])
            key = frozenset((u, v))
            seglen[key] = min(seglen.get(key, math.inf), w)
            if not self.graph.has_edge(u, v) or w < self.graph[u][v]["weight"]:
                self.graph.add_edge(u, v, weight=w)
                pts = wkt_points(d["geometry"]) if d.get("geometry") else [self.xy[u], self.xy[v]]
                dist = lambda a, b: (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2
                if dist(pts[0], self.xy[u]) + dist(pts[-1], self.xy[v]) > dist(pts[-1], self.xy[u]) + dist(pts[0], self.xy[v]):
                    pts.reverse()
                self.graph[u][v]["geometry"] = pts
        self.index, self.segments, self.start = {}, [], []
        for u, v, d in self.graph.edges(data=True):
            key = frozenset((u, v))
            if key in self.index:
                continue
            self.index[key] = len(self.segments)
            self.start.append(u)
            ints = [(round(p[0] * Q), round(p[1] * Q)) for p in d["geometry"]]
            flat = [seglen[key], ints[0][0], ints[0][1]]
            for (x0, y0), (x1, y1) in zip(ints, ints[1:]):
                flat += [x1 - x0, y1 - y0]
            self.segments.append(flat)
        self.length = [s[0] for s in self.segments]
        self.network_km = sum(self.length) / 1000
        xs = [p[0] for p in self.xy.values()]
        ys = [p[1] for p in self.xy.values()]
        self.bounds = [min(xs), min(ys), max(xs), max(ys)]

    def signed(self, u, v):
        i = self.index[frozenset((u, v))]
        return i * 2 + (0 if self.start[i] == u else 1)

    def write(self, city):
        out = {"network_km": round(self.network_km, 3), "bounds": [round(x, 5) for x in self.bounds], "q": Q,
               "segments": [[round(s[0], 1)] + s[1:] for s in self.segments]}
        (DATA / f"streets_{city}.json").write_text(json.dumps(out, separators=(",", ":")))


def route_paths(streets, entry, routes, cache):
    """Signed segment ids of every route, depot -> customers -> depot, checked against the distance matrix."""
    nodes = [entry["depot"], *entry["customers"]]
    D = entry["dist_matrix"]
    out = []
    for route in routes:
        ids = []
        for a, b in zip([0, *route], [*route, 0]):
            if (a, b) not in cache:
                cache[(a, b)] = nx.shortest_path(streets.graph, nodes[a], nodes[b], weight="weight")
            path = cache[(a, b)]
            length = sum(streets.graph[u][v]["weight"] for u, v in zip(path, path[1:]))
            assert abs(length - D[a][b]) < 0.05, ("leg length differs from the instance distance", a, b, length, D[a][b])
            ids += [streets.signed(u, v) for u, v in zip(path, path[1:])]
        out.append(ids)
    return out


def coverage(streets, paths):
    used = defaultdict(int)
    for route in paths:
        for i in {v >> 1 for v in route}:
            used[i] += 1
    unique = sum(streets.length[i] for i in used) / 1000
    shared = sum(streets.length[i] for i, n in used.items() if n >= 2) / 1000
    return unique, shared


def latest(records, *key):
    table = {}
    for r in records:
        if "error" not in r:
            table[tuple(r[k] for k in key)] = r
    return table


def best_candidate(entry, record):
    best = None
    for s in record["solutions"]:
        if s.get("repaired_routes"):
            length = check_routes(entry, s["repaired_routes"])
            assert abs(length - s["repaired_m"]) < 1e-3
            if best is None or length < best[0]:
                best = (length, s)
    return best


def main():
    (DATA / "cvrp").mkdir(parents=True, exist_ok=True)
    index, cover_rows, mismatch = {}, [], []
    for city in CITIES:
        streets = Streets(city)
        streets.write(city)
        print(f"{city}: {len(streets.segments)} segments, network {streets.network_km:.1f} km", flush=True)
        folder = ROOT / "experiments" / "cities_cvrp" / city
        main_log = latest(rows(folder / "fixed_w0.5_c0.1" / "scaling_10000ms.jsonl"), "size", "instance", "solver")
        anytime = {ms: latest(rows(folder / "anytime" / f"anytime_{ms}ms.jsonl"), "size", "instance", "solver") for ms in ANYTIME_MS}
        classic = {(r["size"], r["instance"], r["method"], r["seconds"]): r for r in rows(folder / "viewer_routes" / "classic_routes.jsonl")}
        large = {(r["size"], r["method"]): r for r in rows(folder / "viewer_routes" / "large.jsonl")}
        logged_hgs = {(r["size"], r["instance"], ms): r for ms in ANYTIME_MS for r in rows(folder / "anytime" / f"hgs_{ms}ms.jsonl")}
        reference = {}
        with (folder / "fixed_w0.5_c0.1" / "scaling_per_instance.csv").open() as handle:
            for r in csv.DictReader(handle):
                reference[(int(r["N"]), int(r["instance"]))] = float(r["best_known_m"])
        hgs_ref = defaultdict(dict)
        for r in rows(ROOT / "data" / "instances" / f"{city}4km_gen" / "reference_hgs.jsonl"):
            hgs_ref[(r["size"], r["instance"])][r["variant"]] = r
        index[city] = {"network_km": round(streets.network_km, 3), "scenes": {}}

        def finish(size, instance, entry, solutions, best_known):
            cache = {}
            for s in solutions:
                s["paths"] = route_paths(streets, entry, s["routes"], cache)
                unique, shared = coverage(streets, s["paths"])
                s["unique_km"], s["shared_km"] = round(unique, 3), round(shared, 3)
                if s["routes"]:
                    cover_rows.append({"city": city, "N": size, "instance": instance, "method": s["method"], "seconds": s["seconds"],
                                       "length_km": round(s["length_m"] / 1000, 3), "vehicles": len(s["routes"]),
                                       "unique_street_km": s["unique_km"], "network_km": round(streets.network_km, 3),
                                       "coverage_pct": round(100 * unique / streets.network_km, 2), "shared_street_km": s["shared_km"]})
            nodes = [entry["depot"], *entry["customers"]]
            scene = {"city": city, "size": size, "instance": instance, "capacity": entry["vehicle_capacity"],
                     "vehicles_available": entry["num_vehicles"], "demands": entry["demands_list"], "best_known_m": best_known,
                     "nodes": [[round(streets.xy[n][0], 5), round(streets.xy[n][1], 5)] for n in nodes],
                     "solutions": [{k: v for k, v in s.items() if k != "routes"} | {"stops": s["routes"]} for s in solutions]}
            (DATA / "cvrp" / f"{city}_N{size}_i{instance}.json").write_text(json.dumps(scene, separators=(",", ":")))

        for size in SIZES:
            entries = {e["instance_idx"]: e for e in json.loads((ROOT / "data/instances" / f"{city}4km_gen" / f"N{size}.json").read_text())}
            index[city]["scenes"][str(size)] = list(range(LIMIT))
            for instance in range(LIMIT):
                entry = entries[instance]
                solutions = []
                for solver, name in (("ae", "ae"), ("sqbm", "sqbm")):
                    sources = [(10, main_log.get((size, instance, solver)), "main run, 10 s")]
                    sources += [(ms / 1000, anytime[ms].get((size, instance, solver)), "anytime run") for ms in ANYTIME_MS]
                    for seconds, rec, source in sources:
                        if rec is None:
                            continue
                        if solver == "sqbm" and source == "anytime run" and (rec.get("weight"), rec.get("capacity_weight")) != WEIGHTS:
                            continue
                        best = best_candidate(entry, rec)
                        item = {"method": name, "seconds": seconds, "source": source, "candidates": len(rec["solutions"]),
                                "execution_s": rec.get("execution_s")}
                        if best is None:
                            item |= {"length_m": None, "routes": []}
                        else:
                            s = best[1]
                            item |= {"length_m": best[0], "routes": [r for r in s["repaired_routes"] if r], "raw_feasible": bool(s["raw_feasible"]),   # unused vehicles are dropped
                                     "repaired": s["routes"] != s["repaired_routes"], "found_at_s": s.get("found_at_s")}
                        solutions.append(item)
                for seconds in (1, 2, 5, 10):
                    r = classic.get((size, instance, "ortools", seconds))
                    if r:
                        logged = (main_log[(size, instance, "ae")].get("ortools_m") if seconds == 10 else
                                  next((x.get("ortools_m") for x in (anytime[int(seconds * 1000)].get((size, instance, s)) for s in ("ae", "sqbm")) if x), None))
                        solutions.append({"method": "ortools", "seconds": seconds, "source": "re-run with routes", "length_m": r["length_m"],
                                          "routes": r["routes"], "logged_m": logged})
                for seconds in (1, 2, 5, 10):
                    if seconds == 10:
                        r = hgs_ref[(size, instance)].get("matched_10s")
                        if r and r["feasible"]:
                            check_routes(entry, r["routes"])
                            solutions.append({"method": "hgs", "seconds": 10, "source": "reference run, 10 s", "length_m": r["length_m"],
                                              "routes": r["routes"], "logged_m": r["length_m"]})
                    else:
                        r = classic.get((size, instance, "hgs", seconds))
                        if r:
                            logged = logged_hgs.get((size, instance, int(seconds * 1000)))
                            solutions.append({"method": "hgs", "seconds": seconds, "source": "re-run with routes", "length_m": r["length_m"],
                                              "routes": r["routes"], "logged_m": logged["length_m"] if logged else None})
                for s in solutions:                                           # the stored length must be the length of the stored routes
                    if s["routes"]:
                        s["length_m"] = check_routes(entry, s["routes"])
                for s in solutions:
                    if s["method"] in ("ortools", "hgs") and s.get("logged_m"):
                        mismatch.append({"city": city, "N": size, "instance": instance, "method": s["method"], "seconds": s["seconds"],
                                         "rerun_m": s["length_m"], "logged_m": s["logged_m"]})
                solutions = [s for s in solutions if s["routes"] or s["method"] in ("ae", "sqbm")]     # an annealer without a feasible answer stays in the list
                finish(size, instance, entry, solutions, reference[(size, instance)])
            print(f"  N={size} done", flush=True)

        for size in LARGE:
            path = ROOT / "data" / "instances" / f"{city}4km_large" / f"N{size}.json"
            if not path.is_file() or (size, "hgs") not in large:
                continue
            entry = json.loads(path.read_text())[0]
            solutions = []
            for method in ("hgs", "ortools"):
                r = large.get((size, method))
                if r:
                    check_routes(entry, r["routes"])
                    solutions.append({"method": method, "seconds": r["seconds"], "source": "large scene", "length_m": r["length_m"], "routes": r["routes"]})
            best_known = min(s["length_m"] for s in solutions)                # reference = the better monolithic 60 s run
            for solver in ("ae", "sqbm", "hgs", "ortools"):                    # decomposition (run_decomp.py): complete stages only
                if not rd.log_path(city, size, solver).is_file():
                    continue
                dscene, first, last, recs = rd.final_state(city, size, solver)
                ok = [r for r in recs if "error" not in r]
                part = [r for r in ok if r["phase"] == "partition"]
                refine = [r for r in ok if r["phase"] == "refine"]
                expected = rd.jobs_of(argparse.Namespace(part=rd.PART, iters=0), size)
                meta = {"pieces": len(part), "piece_size": round(size / max(1, len(part))), "steps": len(refine), "accepted": sum(bool(r["accepted"]) for r in refine),
                        "fallbacks": sum(bool(r["fallback"]) for r in part), "cloud_jobs": len(part) + len(refine), "max_bits": max([r["bits"] for r in ok] or [0])}
                if first and len(part) == expected[0]:
                    solutions.append({"method": f"{solver}_dec", "stage": "partition", "seconds": round(sum(r["seconds"] for r in part)), "source": "decomposition",
                                      "length_m": dscene.check(first), "routes": first, **meta | {"steps": 0, "accepted": 0, "cloud_jobs": len(part)}})
                if last and len(refine) == expected[1] and len(part) == expected[0]:
                    solutions.append({"method": f"{solver}_dec", "stage": "refined", "seconds": round(sum(r["seconds"] for r in part + refine)), "source": "decomposition",
                                      "length_m": dscene.check(last), "routes": last, **meta})
            index[city]["scenes"][str(size)] = [0]
            finish(size, 0, entry, solutions, best_known)
            T = stop_limit(entry["demands_list"], entry["vehicle_capacity"], entry["num_vehicles"])
            scene_path = DATA / "cvrp" / f"{city}_N{size}_i0.json"
            scene = json.loads(scene_path.read_text())
            scene["qubo_bits"] = entry["num_vehicles"] * T * (size + 1) + entry["num_vehicles"] * T
            scene["qubo_note"] = "K*T*(N+1) + K*T binary variables of the direct CVRP-QUBO; T = stops per vehicle used by the experiments"
            scene_path.write_text(json.dumps(scene, separators=(",", ":")))
            print(f"  large N={size} done", flush=True)

    (DATA / "cvrp" / "index.json").write_text(json.dumps(index, separators=(",", ":")))
    cover_path = ROOT / "experiments" / "cities_cvrp" / "route_coverage.csv"
    with cover_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(cover_rows[0]))
        writer.writeheader()
        writer.writerows(cover_rows)
    mismatch_path = ROOT / "experiments" / "cities_cvrp" / "viewer_rerun_vs_logged.csv"
    with mismatch_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["city", "N", "instance", "method", "seconds", "rerun_m", "logged_m"])
        writer.writeheader()
        writer.writerows(mismatch)
    print("coverage rows", len(cover_rows), "| rerun-vs-logged rows", len(mismatch))


if __name__ == "__main__":
    main()
