#!/usr/bin/env python3
"""Recover recorded route-selection solutions and street geometry, verify logged objectives."""
import json, math, sys
from pathlib import Path
from collections import Counter
import networkx as nx
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from route_pool import best_order
OUT=Path(__file__).resolve().parent/'data'
RES=ROOT/'experiments/cities_2026-12-11'
def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
def geom(d,u,v,xy):
    s=d.get('geometry')
    if not s: return [xy[u],xy[v]]
    pts=[[float(x) for x in part.strip().split()[:2]] for part in s[s.index('(')+1:s.rindex(')')].split(',')]
    dist=lambda a,b:(a[0]-b[0])**2+(a[1]-b[1])**2
    if dist(pts[0],xy[u])+dist(pts[-1],xy[v]) > dist(pts[-1],xy[u])+dist(pts[0],xy[v]): pts.reverse()
    return pts
for city in ('almaty','newyork','london','tokyo'):
    instdir='center4km_confirm' if city=='almaty' else f'{city}4km_confirm'
    entry=next(e for e in json.loads((ROOT/f'data/instances/{instdir}/N70.json').read_text()) if e['instance_idx']==0)
    gp=ROOT/('almaty_graph_data/almaty_center_4km.graphml' if city=='almaty' else f'city_graph_data/{city}_center_4km.graphml')
    raw=nx.read_graphml(gp); xy={n:[float(d['x']),float(d['y'])] for n,d in raw.nodes(data=True)}
    lat=sum(y for x,y in xy.values())/len(xy);k=math.cos(math.radians(lat));x0=min(x for x,y in xy.values());y0=min(y for x,y in xy.values())
    def cv(p): return [round((p[0]-x0)*k,7),round(p[1]-y0,7)]
    graph=nx.DiGraph();seglen={}
    for u,v,d in raw.edges(data=True):
        w=float(d['length']);key=frozenset((u,v));seglen[key]=min(seglen.get(key,float('inf')),w)
        if not graph.has_edge(u,v) or w<graph[u][v]['weight']: graph.add_edge(u,v,weight=w,geometry=geom(d,u,v,xy))
    edges=[[cv(p) for p in d['geometry']] for u,v,d in graph.edges(data=True)]
    roads=[]
    for u,v,d in raw.edges(data=True):
        kind=str(d.get('highway','residential')).lower()
        level=2 if any(t in kind for t in ('motorway','trunk','primary')) else 1 if any(t in kind for t in ('secondary','tertiary')) else 0
        if level:
            points=[cv(p) for p in geom(d,u,v,xy)]
            name=d.get('name','')
            if name.startswith('['): name=name.strip('[]').split(',')[0].strip(" '\"")
            roads.append({'path':points,'level':level,'name':name})
    alpha=json.loads((RES/f'selectors/{city}/selected_alpha.json').read_text()); logs=rows(RES/f'selectors/{city}/full.jsonl')
    solutions={}
    for method in ('ae','sa','sqbm'):
        target=alpha['ae' if method=='ae' else 'sqbm']
        candidates=[r for r in logs if r.get('selector')==method and r.get('instance')==0 and r.get('alpha')==target and r.get('total') is not None]
        source=f'experiments/cities_2026-12-11/selectors/{city}/full.jsonl'
        if method=='ae' and not candidates and target==2:
            source='experiments/ising_pilot/selection_lam8/cloud.jsonl' if city=='almaty' else f'experiments/cities_2026-12-11/ae/{city}/cloud.jsonl'
            candidates=[r for r in rows(ROOT/source) if r.get('selector')=='ae' and r.get('instance')==0 and r.get('size')==70 and r.get('alpha')==target and r.get('total') is not None]
        assert candidates,(city,method)
        rec=candidates[-1]; ordered=[best_order(entry['dist_matrix'],r)[1] for r in rec['routes']]
        solutions[method]={'ordered':ordered,'total':rec['total'],'length':rec['length_km'],'shared':rec['shared_km'],'raw':rec['best_was_raw'],'moved':rec['customers_moved'],'samples':rec['solutions'],'alpha':target,'source':source,'reconstructed_order':True}
    map_source=f'experiments/cities_2026-12-11/maps/routes_{city}_N70_i0_lam8.json'
    alns=json.loads((ROOT/map_source).read_text())['alns']
    baseline=next(r for r in rows(RES/f'{city}/results.jsonl') if r.get('size')==70 and r.get('instance')==0 and r.get('lam')==8 and r.get('solver')=='alns')
    solutions['alns']={'ordered':alns['routes'],'total':alns['total'],'length':alns['length_km'],'shared':alns['shared_km'],'baseline_total':baseline['total'],'source':map_source,'baseline_source':f'experiments/cities_2026-12-11/{city}/results.jsonl','reconstructed_order':False}
    nodes=[entry['depot'],*entry['customers']]
    for method,s in solutions.items():
        out=[];used=Counter();segment_geometry={};length=0
        assert sorted(x for r in s['ordered'] for x in r)==list(range(1,71))
        for route in s.pop('ordered'):
            assert sum(entry['demands_list'][i-1] for i in route)<=entry['vehicle_capacity']
            path=[];visited=set();stops=[0,*route,0]
            for a,b in zip(stops,stops[1:]):
                length+=entry['dist_matrix'][a][b]
                nodepath=nx.shortest_path(graph,nodes[a],nodes[b],weight='weight')
                for u,v in zip(nodepath,nodepath[1:]):
                    seg=frozenset((u,v));visited.add(seg);p=[cv(x) for x in graph[u][v]['geometry']];segment_geometry.setdefault(seg,p);path.extend(p if not path else p[1:])
            used.update(visited);out.append({'stops':route,'path':path,'load':sum(entry['demands_list'][i-1] for i in route)})
        shared=sum(seglen[e]*n*(n-1)/2 for e,n in used.items())/1000
        assert abs(length/1000-s['length'])<.001,(city,method,length/1000,s['length'])
        assert abs(shared-s['shared'])<.001,(city,method,shared,s['shared'])
        s['routes']=out
        s['shared_segments']=[{'path':segment_geometry[seg], 'vehicles':count, 'length_m':seglen[seg]} for seg,count in used.items() if count>=2]
        assert abs(sum(e['length_m']*e['vehicles']*(e['vehicles']-1)/2 for e in s['shared_segments'])/1000-s['shared'])<.001
    result={'projection': {'lon_origin': x0, 'lat_origin': y0, 'longitude_scale': k}, 'bounds':[max(cv(p)[0] for p in xy.values()),max(cv(p)[1] for p in xy.values())],'edges':edges,'roads':roads,'nodes':[cv(xy[n]) for n in nodes],'solutions':solutions}
    (OUT/f'selection_{city}.json').write_text(json.dumps(result,separators=(',',':')))
    print(city, 'verified all four objectives',flush=True)
