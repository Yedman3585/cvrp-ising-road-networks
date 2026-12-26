#!/usr/bin/env python3
"""N = 10..40 instances for the size sweep: same protocol as build_city.py (seed per city and size, K = ceil(N/4), capacity 60),
written to data/instances/<city>4km_small/ so the N = 50, 70 files and their manifest stay untouched.

    python3 gen_small_instances.py --city newyork --sizes 10 20 30 40 --count 8
"""
import argparse
from pathlib import Path

import build_city as bc

ap = argparse.ArgumentParser()
ap.add_argument("--city", default="newyork")
ap.add_argument("--sizes", type=int, nargs="+", default=[10, 20, 30, 40])
ap.add_argument("--count", type=int, default=8)
ap.add_argument("--root", default=None, help="GNN_QUBO folder (default: next to this script)")
a = ap.parse_args()
if a.root:
    bc.ROOT = Path(a.root)
bc.instance_dir = lambda city: bc.ROOT / "data/instances" / f"{city}4km_small"
bc.build_instances(a.city, a.count, a.sizes)
