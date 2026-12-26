# Four-city explorer: two pages

Run `python3 -m http.server 8000 --bind 127.0.0.1` in this directory, then open http://127.0.0.1:8000/ (needs internet for MapLibre and the OpenFreeMap basemap, and a WebGL-capable browser).

| Page | Shows | Data | Built by |
|---|---|---|---|
| `index.html` | Route selection with a shared-street penalty: N = 70, instance 0, lambda = 8, AE / SA / SQBM+ / ALNS | `data/selection_<city>.json` | `build_selection.py` |
| `cvrp.html` | Plain CVRP: N = 20, 30, 50, 70 (instances 0-7) and two large classical scenes (N = 200, 500); AE, SQBM+, OR-Tools, HGS at time limits of 1, 2, 5 and 10 s (60 s for the large scenes); two methods side by side, a method x time table per instance, street coverage on every card | `data/streets_<city>.json`, `data/cvrp/<city>_N<N>_i<k>.json`, `data/cvrp/index.json` | `classic_routes.py`, `build_cvrp.py` |

## What `cvrp.html` is made of, and what it is not

* **AE and SQBM+**: the best re-checked solution of a logged run, chosen by the same rule as the summary tables (the shortest candidate after repair, length re-measured on the stored distance matrix). 10 s comes from the main experiment (`experiments/cities_cvrp/<city>/fixed_w0.5_c0.1/scaling_10000ms.jsonl`), 1, 2 and 5 s from the anytime runs (`.../anytime/anytime_<T>ms.jsonl`, `run_anytime.py`). For the anytime runs the card also shows when the best candidate was found (`found_at_s`, reported by the Amplify SDK). An annealer answer without a feasible solution after repair is shown as such (N = 70, SQBM+ at 1-2 s), not skipped.
* **OR-Tools and HGS**: the logs keep only the length for OR-Tools and the routes of HGS only at 10 s, so `classic_routes.py rerun` solved the stored instances again with the same calls as the experiments (`benchmark_ortools.solve_ortools`, `reference_hgs.solve(entry, T, None, 3)`) and kept the routes. Both are limited by wall-clock time, so a re-run on another machine differs slightly from the logged value; the card shows both numbers when they differ by more than 0.05%, and `experiments/cities_cvrp/viewer_rerun_vs_logged.csv` lists every pair. HGS at 10 s is the stored `matched_10s` reference run.
* **Each time limit is an independent run.** The cloud solvers expose no internal state, so there is no trajectory of one annealing run to animate; the table of method x time limit is an "anytime" view built from separate runs. The moving vehicles only illustrate the final routes: simultaneous departure, equal proportion of path length.
* **Large scenes** (N = 200, 500, one instance per city, new seed range, same protocol as `build_city.py`): HGS and OR-Tools at 60 s. The annealers were not run: the direct CVRP-QUBO needs K*T*(N+1) + K*T binary variables, which is far above the 16 000-bit limit of the free plan (the number is printed on the annealer card). They show how many more streets a larger problem touches; they are not annealer results and the reference for the gap there is the better of the two classical solutions.
* **Decomposition on the large scenes** (`run_decomp.py`): the direct QUBO does not fit the free tier, so the large scenes also carry a decomposition method: customers are cut into about 30-customer sectors by polar angle around the depot, each sector is solved as a plain CVRP of its own (one job, 10 s, same model and repair as the main experiment), then P refine steps re-solve neighbouring routes. Four methods share the pipeline (AE, SQBM+, and HGS and OR-Tools as classical controls). The "seconds" of these rows are the sum of the sub-problem limits (N = 200: 70 s after the partition, 140 s after refining; N = 500: 170 / 340 s), not one continuous run, and they exceed the 60 s of the monolithic rows. Results (mean over the four cities, gap to the better monolithic run): HGS 2.9 / 3.7 %, OR-Tools 3.8 / 4.8 %, AE 5.1 / 6.6 %, SQBM+ 6.3 / 7.1 % for N = 200 / 500 after refining; see the main README, section 3.10. Gap = to the better of the two monolithic 60 s runs (always HGS here).
* **Street coverage** = length of the distinct street segments driven by at least one vehicle / length of the street network of the study area (undirected segments between graph nodes). Tables: `experiments/cities_cvrp/route_coverage.csv` (every stored solution of `cvrp.html`) and `experiments/cities_cvrp/selection_route_coverage.csv` (the four methods of `index.html`).

Rebuild (from the repository root; `classic_routes.py` needs `ortools` and `pyvrp`, `build_cvrp.py` needs `networkx`):

```bash
python3 route_viewer/classic_routes.py rerun            # 704 solves, about 25 min on two cores per two cities; resumes
python3 route_viewer/classic_routes.py large            # N = 200 and 500, 60 s per solver
python3 run_decomp.py run --solvers hgs ortools      # decomposition controls on the CPU (192 jobs each)
python3 route_viewer/build_cvrp.py                      # streets_<city>.json, data/cvrp/*.json, coverage csv
python3 route_viewer/selection_coverage.py              # coverage of the route-selection scenes
```

PyVRP's wheel needs a recent macOS; on an older one run `classic_routes.py` on another machine and copy `experiments/cities_cvrp/<city>/viewer_routes/*.jsonl` back.

---

# Four-city route selection explorer (`index.html`)

Run `python3 -m http.server 8000 --bind 127.0.0.1` in this directory, then open http://127.0.0.1:8000/.

Shows the full-pool, N=70, instance 0, λ=8 route-selection results for AE, SA (`dwave-samplers`, the successor to neal) and SQBM+, plus ALNS. The logged methods retain only the selected result, not a time series of internal states; the viewer does not invent one. Animation depicts illustrative vehicle movement over the saved final paths: it assumes a simultaneous departure and advances each route by equal proportions, not real travel time or solver steps. The selection logs store each route as an unordered customer set. `build_selection.py` recovers its ordering using the same `route_pool.best_order` Held–Karp routine that built the pool, then verifies length and shared-street penalty against the original record for every displayed method and city. The GraphML edge geometry is retained; paths follow directed shortest paths. Coordinates are converted back to geographic longitude/latitude using the recorded export projection. The interactive 3D basemap uses MapLibre GL JS and OpenFreeMap vector tiles based on OpenStreetMap; it needs internet and a WebGL-capable browser. Building outlines and heights depend on coverage in OpenStreetMap and do not come from the experiment graph.

ALNS is a distinct saved rerun from `experiments/cities_2026-12-11/maps`; the baseline used for the paper's comparisons lives in the city `results.jsonl` files but contains no routes. The viewer shows both objective values and labels the mapped ALNS solution as a rerun. This is not a reproduction of the baseline solver's internal search. For all methods the single displayed instance is illustrative, not the aggregate statistical result.

To regenerate data, install NetworkX, NumPy, SciPy and pandas, then run `python3 build_selection.py`. It reads the original files without changing them. The earlier CVRP dataset generator `build_data.py` remains available but is superseded for plain CVRP by `build_cvrp.py` (`cvrp.html`); `index.html` is dedicated to the route-selection experiment in which neal was used.

For the zoomed-out overview, `build_buildings.py` extracts detailed zoom-14 OpenFreeMap building polygons for each study area into `data/buildings_<city>.geojson`. These files are rendered below zoom 14, while the normal basemap is used at higher zoom. The separate data comes from a current OpenStreetMap-derived basemap, not from the historical experiment graph; building completeness and height coverage vary. The script needs `mapbox-vector-tile` and requests only tiles intersecting the four study areas.

The comparison view shows two recorded final solutions for the same city and instance. The camera is synchronized between maps. Red overlays identify undirected street segments used by two or more distinct routes in the solution, with line width increasing with vehicle count. They are computed from the same per-route segment sets and segment weights as the original shared-street objective. The stacked bars compare distance and eight times the pair-weighted shared-segment length, on the same scale; the red map overlay is not a claim about measured traffic. The ALNS route map is a separate rerun, not the routes from the original benchmark. Neither the animation nor these static metrics records a solver's internal optimization trajectory.


# Numbers (see the main README, sections 3.8-3.9)

- Median street coverage of plain-CVRP solutions, % of the network (N = 20 / 30 / 50 / 70 / 200 / 500): Almaty 13.2 / 16.1 / 22.2 / 27.4 / 44.7 / 59.7; New York 10.1 / 12.5 / 17.4 / 21.2 / 35.1 / 47.3; London 7.0 / 9.1 / 12.6 / 16.0 / 26.7 / 39.9; Tokyo 4.4 / 6.1 / 9.1 / 11.5 / 20.3 / 31.5 (over all stored solutions of a scene, decomposition solutions included for N = 200 / 500).
- Rerun vs logged length (`experiments/cities_cvrp/viewer_rerun_vs_logged.csv`): OR-Tools is on average 0.38-0.47 % longer than the logs (max +6.85 %), HGS differs by -0.04 to 0.00 % on average. Both are wall-clock limited, so a rerun is not bit-identical.
- Unused vehicles of annealer solutions (empty routes) are dropped by `build_cvrp.py`, so the vehicle count on a card is the number of non-empty routes.
