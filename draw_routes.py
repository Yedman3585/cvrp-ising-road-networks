#!/usr/bin/env python3
"""Route maps on the street graph: plain-length routes (HGS) against congestion-aware routes (ALNS), same instance.

    python draw_routes.py --city tokyo --size 70 --instance 0 --lam 8 --seconds 10 --out DIR

Two panels per figure: left, PyVRP HGS minimising length only; right, ALNS minimising length + lam * shared-street penalty.
Both are scored at the same lam by the independent evaluator of run_classics.py. Every route is drawn along its street paths in
its own colour; street segments used by two or more vehicles are overdrawn in red, thicker the more vehicles share them.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.collections import LineCollection

import run_classics as rc


NAMES = {"newyork": "New York", "london": "London", "tokyo": "Tokyo", "almaty": "Almaty"}


def coords(graphfile):
    """Node positions in km east/north of the south-west corner of the graph."""
    raw = nx.read_graphml(graphfile)
    xy = {n: (float(d["x"]), float(d["y"])) for n, d in raw.nodes(data=True)}
    x0 = min(p[0] for p in xy.values())
    y0 = min(p[1] for p in xy.values())
    kx = np.cos(np.radians(np.mean([p[1] for p in xy.values()]))) * 111.32
    return {n: ((x - x0) * kx, (y - y0) * 110.57) for n, (x, y) in xy.items()}


def route_segments(entry, graph, route):
    """Street segments (node pairs) of one route, depot -> stops -> depot, along shortest paths."""
    nodes = [entry["depot"], *entry["customers"]]
    stops = [0, *route, 0]
    segs = []
    for a, b in zip(stops, stops[1:]):
        p = nx.shortest_path(graph, nodes[a], nodes[b], weight="w")
        segs += list(zip(p, p[1:]))
    return segs


def draw(ax, entry, graph, xy, routes, title, score):
    base = [[xy[u], xy[v]] for u, v in graph.edges()]
    ax.add_collection(LineCollection(base, colors="#d9d9d9", linewidths=0.35, zorder=1))
    tab = plt.get_cmap("tab20")
    palette = [tab(i) for i in (0, 1, 2, 3, 4, 5, 8, 9, 10, 14, 16, 17, 18, 19)]   # no reds: red is reserved for shared streets
    count = Counter()
    per_route = []
    for r in routes:
        segs = route_segments(entry, graph, r)
        per_route.append(segs)
        for seg in {frozenset(s) for s in segs}:
            count[seg] += 1
    for k, segs in enumerate(per_route):
        lines = [[xy[u], xy[v]] for u, v in segs]
        ax.add_collection(LineCollection(lines, colors=[palette[k % len(palette)]], linewidths=1.4, alpha=0.9, zorder=2))
    shared = [(seg, c) for seg, c in count.items() if c >= 2]
    for c in sorted({c for _, c in shared}):
        lines = [[xy[u], xy[v]] for seg, cc in shared if cc == c for u, v in [tuple(seg)]]
        ax.add_collection(LineCollection(lines, colors="#d7191c", linewidths=1.2 + 1.1 * (c - 2), alpha=0.85, zorder=3))
    cust = np.array([xy[n] for n in entry["customers"]])
    ax.scatter(cust[:, 0], cust[:, 1], s=9, c="k", zorder=4)
    d = xy[entry["depot"]]
    ax.scatter([d[0]], [d[1]], s=140, marker="*", c="gold", edgecolors="k", linewidths=0.8, zorder=5)
    ax.set_aspect("equal")
    ax.autoscale()
    ax.margins(0.02)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, loc="left", fontsize=10)
    ax.set_xlabel(score, fontsize=9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default="almaty")
    ap.add_argument("--size", type=int, default=70)
    ap.add_argument("--instance", type=int, default=0)
    ap.add_argument("--lam", type=float, default=8.0)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="maps")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    instdir, graphfile = rc.city_paths(args.city)
    graph, seglen = rc.load_graph(graphfile)
    xy = coords(graphfile)
    entry = next(e for e in json.loads((instdir / f"N{args.size}.json").read_text()) if e["instance_idx"] == args.instance)
    legs, index = rc.street_legs(entry, graph)
    if not rc.BIN.is_file():
        rc.build()
    hgs_routes, _, _ = rc.run_hgs(entry, args.seconds, args.seed)
    alns_routes, _, _ = rc.run_alns(entry, legs, index, seglen, args.lam, args.seconds, args.seed, 0)
    res = {}
    for name, routes in (("hgs", hgs_routes), ("alns", alns_routes)):
        ok, length, shared, total = rc.evaluate_routes(entry, legs, index, seglen, args.lam, routes)
        assert ok, f"{name} routes infeasible"
        res[name] = dict(routes=routes, length_km=length, shared_km=shared, total=total, vehicles=len(routes))
        print(name, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in res[name].items() if k != "routes"})
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6))
    pen = lambda r: f"{r['length_km']:.1f} km, shared streets {r['shared_km']:.1f} km, objective {r['total']:.1f}, {r['vehicles']} routes"
    draw(axes[0], entry, graph, xy, res["hgs"]["routes"], "Shortest routes (HGS, length only)", pen(res["hgs"]))
    draw(axes[1], entry, graph, xy, res["alns"]["routes"], f"Congestion-aware routes (ALNS, lambda = {args.lam:g})", pen(res["alns"]))
    fig.suptitle(f"{NAMES.get(args.city, args.city.title())}, {args.size} customers, instance {args.instance}. Star = depot, dots = customers, red = street used by 2+ vehicles (thicker = more)",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    base = out / f"routes_{args.city}_N{args.size}_i{args.instance}_lam{args.lam:g}"
    fig.savefig(base.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    (base.with_suffix(".json")).write_text(json.dumps(dict(city=args.city, size=args.size, instance=args.instance, lam=args.lam,
                                                          seconds=args.seconds, seed=args.seed, **res)))
    print("saved", base.with_suffix(".png"))


if __name__ == "__main__":
    main()
