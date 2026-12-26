#!/usr/bin/env python3
"""Extract detailed OpenFreeMap building footprints for the four recorded study areas.

Requires: pip install mapbox-vector-tile (and its dependencies). Downloads only
z14 tiles intersecting each study area's bounding box, at most four requests at a time.
"""
import concurrent.futures, json, math, sys, time, urllib.request
from pathlib import Path
import mapbox_vector_tile
from shapely.geometry import shape, mapping, box
from shapely.ops import transform
from shapely import make_valid
from shapely.errors import GEOSException

HERE=Path(__file__).resolve().parent
UA='CVRP-four-city-research-viewer/1.0 (local research map; OpenStreetMap attribution)'
def get(url):
    for retry in range(3):
        try:
            req=urllib.request.Request(url,headers={'User-Agent':UA})
            with urllib.request.urlopen(req,timeout=45) as r:return r.read()
        except Exception:
            if retry==2:raise
            time.sleep(1+retry*2)

def tile(lon,lat,z):
    n=2**z
    return int((lon+180)/360*n),int((1-math.asinh(math.tan(math.radians(lat)))/math.pi)/2*n)
def unpack(city):
    d=json.loads((HERE/f'data/selection_{city}.json').read_text());p=d['projection'];b=d['bounds']
    west,south=p['lon_origin'],p['lat_origin'];east=west+b[0]/p['longitude_scale'];north=south+b[1]
    z=14;x0,y1=tile(west,south,z);x1,y0=tile(east,north,z)
    return west,south,east,north,[(z,x,y) for x in range(x0,x1+1) for y in range(y0,y1+1)]
def extract(tiledef,template):
    z,x,y=tiledef;url=template.replace('{z}',str(z)).replace('{x}',str(x)).replace('{y}',str(y));raw=get(url)
    data=mapbox_vector_tile.decode(raw);layer=data.get('building',{});extent=layer.get('extent',4096);output=[];clip=box(0,0,extent,extent);n=2**z
    def unproject(px,py,zval=None):
        lon=round((x+px/extent)/n*360-180,6)
        merc=math.pi*(1-2*(y+1-py/extent)/n)
        lat=round(math.degrees(math.atan(math.sinh(merc))),6)
        return lon,lat
    for f in layer.get('features',[]):
        props=f.get('properties',{})
        if props.get('hide_3d'):continue
        try:
            geom=shape(f['geometry'])
            if not geom.is_valid: geom=make_valid(geom)
            geom=geom.intersection(clip)
            if geom.is_empty or geom.geom_type not in ('Polygon','MultiPolygon'):continue
            geom=transform(unproject,geom)
            height=props.get('render_height',0);base=props.get('render_min_height',0)
            output.append({'type':'Feature','geometry':mapping(geom),'properties':{'height':height if isinstance(height,(int,float)) else 0,'base':base if isinstance(base,(int,float)) else 0}})
        except (ValueError,TypeError,GEOSException):continue
    return output,len(raw)

def main():
    metadata=json.loads(get('https://tiles.openfreemap.org/planet'));template=metadata['tiles'][0]
    for city in ('almaty','newyork','london','tokyo'):
        *bounds,tiles=unpack(city);features=[];size=0
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            for fs,nbytes in pool.map(lambda t:extract(t,template),tiles):
                size+=nbytes
                if size>50_000_000:raise RuntimeError(f'{city}: download exceeds 50 MB')
                features.extend(fs)
        result={'type':'FeatureCollection','features':features,'metadata':{'source':'OpenFreeMap / OpenStreetMap','tiles':len(tiles),'zoom':14,'tile_url':template,'study_bounds':bounds}}
        out=HERE/f'data/buildings_{city}.geojson';out.write_text(json.dumps(result,separators=(',',':')))
        print(f'{city}: {len(tiles)} tiles, {size/1e6:.1f} MB downloaded, {len(features)} polygons, {out.stat().st_size/1e6:.1f} MB GeoJSON',flush=True)
if __name__=='__main__':main()
