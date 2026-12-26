# Data notice

## OpenStreetMap

The road graphs (`city_graph_data/`, `almaty_graph_data/`), the CVRP instances in `data/instances/`
(vertex coordinates, road-distance matrices), the street and building geometries in `route_viewer/data/`
and the route geometries stored with the results are derived from OpenStreetMap.

> © OpenStreetMap contributors. Data available under the Open Database Licence (ODbL) 1.0,
> https://www.openstreetmap.org/copyright

If you redistribute these files or a database derived from them, you must keep this attribution and
offer the derived database under the ODbL (share-alike). The MIT licence of this repository applies to
the source code only. `TODO(author): confirm the licence choice for the derived data (ODbL or compatible) before publication.`

## CVRPLIB

`data/instances/cvrplib` contains five public benchmark instances (E-n13-k4, P-n16-k8, E-n22-k4, B-n31-k5,
A-n32-k5). Please cite the original sources of the instances and CVRPLIB (Uchoa et al., 2017) when using them.

## Solver output

Files under `experiments/` contain the answers returned by Fixstars Amplify AE and Toshiba SQBM+ (through the
Amplify SDK, free plan) and by classical solvers. Use of the cloud services is subject to the providers' terms.
No access tokens are stored in this repository.
