#!/usr/bin/env python3
"""Street coverage of the route-selection scenes shown on index.html (N = 70, instance 0, lambda = 8), for all four cities.

    python route_viewer/selection_coverage.py     # writes experiments/cities_cvrp/selection_route_coverage.csv

Uses the routes stored in data/selection_<city>.json (customer order recovered by build_selection.py) and the same street-segment
definition as build_cvrp.py: a segment is an undirected street piece between two graph nodes, its length is the shorter of the stored
edge lengths. Every route is re-driven on the graph and the total length must equal the length stored for the solution.
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_cvrp as bc                                   # noqa: E402

ROOT = bc.ROOT


def main():
    out = []
    for city in bc.CITIES:
        streets = bc.Streets(city)
        instdir = "center4km_confirm" if city == "almaty" else f"{city}4km_confirm"
        entry = next(e for e in json.loads((ROOT / f"data/instances/{instdir}/N70.json").read_text()) if e["instance_idx"] == 0)
        selection = json.loads((bc.DATA / f"selection_{city}.json").read_text())
        for method, s in selection["solutions"].items():
            routes = [r["stops"] for r in s["routes"]]
            cache = {}
            paths = bc.route_paths(streets, entry, routes, cache)
            length_km = sum(entry["dist_matrix"][a][b] for r in routes for a, b in zip([0, *r], [*r, 0])) / 1000
            assert abs(length_km - s["length"]) < 0.001, (city, method, length_km, s["length"])
            unique, shared = bc.coverage(streets, paths)
            out.append({"city": city, "method": method, "vehicles": len(routes), "length_km": round(length_km, 2),
                        "unique_street_km": round(unique, 2), "network_km": round(streets.network_km, 1),
                        "coverage_pct": round(100 * unique / streets.network_km, 1), "shared_street_km": round(shared, 2)})
            print(out[-1], flush=True)
    path = ROOT / "experiments" / "cities_cvrp" / "selection_route_coverage.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)


if __name__ == "__main__":
    main()
