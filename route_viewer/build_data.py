#!/usr/bin/env python3
"""Export recorded instance-0 CVRP solutions and directed street paths for the viewer."""
import json, math
from pathlib import Path
import networkx as nx

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / 'data'
for city in ('almaty', 'newyork', 'london', 'tokyo'):
    graph_path = ROOT / ('almaty_graph_data/almaty_center_4km.graphml' if city == 'almaty' else f'city_graph_data/{city}_center_4km.graphml')
    raw = nx.read_graphml(graph_path)
    xy = {n: (float(d['x']), float(d['y'])) for n, d in raw.nodes(data=True)}
    lat = sum(p[1] for p in xy.values()) / len(xy)
    k = math.cos(math.radians(lat))
    x0, y0 = min(x for x,y in xy.values()), min(y for x,y in xy.values())
    coords = {n: [round((x-x0)*k, 6), round(y-y0, 6)] for n,(x,y) in xy.items()}
    graph = nx.DiGraph()
    for u,v,d in raw.edges(data=True):
        w = float(d['length'])
        if not graph.has_edge(u,v) or w < graph[u][v]['weight']:
            graph.add_edge(u,v,weight=w)
    edges = [[coords[u],coords[v]] for u,v in set(tuple(sorted((u,v))) for u,v in graph.edges())]
    log = ROOT / f'experiments/cities_cvrp/{city}/fixed_w0.5_c0.1/scaling_10000ms.jsonl'
    records = [json.loads(line) for line in log.open()]
    sizes = {}
    for size in (20,30,50,70):
        entry = next(e for e in json.loads((ROOT / f'data/instances/{city}4km_gen/N{size}.json').read_text()) if e['instance_idx']==0)
        nodes = [entry['depot'], *entry['customers']]
        solvers = {}
        for solver in ('ae','sqbm'):
            record = next(r for r in records if r['size']==size and r['instance']==0 and r['solver']==solver)
            candidates = [s for s in record['solutions'] if s.get('repaired_routes') is not None and s.get('repaired_m') is not None]
            if not candidates: continue
            best = min(candidates, key=lambda s:s['repaired_m'])
            routes = []
            for route in best['repaired_routes']:
                if not route: continue
                stops = [0,*route,0]
                path = []
                for a,b in zip(stops, stops[1:]):
                    part = nx.shortest_path(graph,nodes[a],nodes[b],weight='weight')
                    path.extend(part if not path else part[1:])
                routes.append({'stops':route,'path':[coords[n] for n in path], 'load':sum(entry['demands_list'][i-1] for i in route)})
            solvers[solver] = {'routes':routes,'distance_m':best['repaired_m'], 'raw_feasible':best['raw_feasible'], 'repaired':best['routes'] != best['repaired_routes'], 'utc':record.get('utc')}
        sizes[str(size)] = {'nodes':[coords[n] for n in nodes], 'demands':entry['demands_list'], 'capacity':entry['vehicle_capacity'], 'solvers':solvers}
    output={'bounds':[max(p[0] for p in coords.values()), max(p[1] for p in coords.values())], 'edges':edges,'sizes':sizes}
    (OUT / f'{city}.json').write_text(json.dumps(output,separators=(',',':')))
    print(city, 'done', flush=True)
