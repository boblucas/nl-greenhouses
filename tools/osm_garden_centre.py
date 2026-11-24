"""OSM shop=garden_centre for NL (nodes, ways, relations) -> data/sources/osm_garden_centre_nl.parquet (RD, points
for nodes, polygons for ways/relations). Garden centres are excluded from the glass-greenhouse target (Bob 2026-11-16)."""
import time
from pathlib import Path

import geopandas as gpd
import requests
from shapely.geometry import Point, Polygon

q = ('[out:json][timeout:600];area["ISO3166-1"="NL"][admin_level=2]->.nl;'
     '(nwr["shop"="garden_centre"](area.nl););out geom;')
for url in ['https://overpass-api.de/api/interpreter', 'https://overpass.kumi.systems/api/interpreter'] * 3:
    try:
        r = requests.post(url, data={'data': q}, timeout=900, headers={'User-Agent': 'kassen-research'})
        r.raise_for_status()
        break
    except Exception as e:  # noqa: BLE001
        print(url, e, flush=True)
        time.sleep(20)
rows = []
for e in r.json()['elements']:
    if e['type'] == 'node':
        g = Point(e['lon'], e['lat'])
    elif e['type'] == 'way' and len(e.get('geometry', [])) >= 4:
        g = Polygon([(p['lon'], p['lat']) for p in e['geometry']])
    elif e['type'] == 'relation':
        outer = [m for m in e.get('members', []) if m.get('role') == 'outer' and len(m.get('geometry', [])) >= 4]
        if not outer:
            continue
        g = Polygon([(p['lon'], p['lat']) for p in outer[0]['geometry']])
    else:
        continue
    rows.append({'osm': f"{e['type']}/{e['id']}", 'name': e.get('tags', {}).get('name', ''), 'geometry': g})
d = gpd.GeoDataFrame(rows, crs=4326).to_crs(28992)
d['geometry'] = [g if g.geom_type == 'Point' else g.buffer(0) for g in d.geometry]
Path('data/sources').mkdir(exist_ok=True)
d.to_parquet('data/sources/osm_garden_centre_nl.parquet')
print(len(d), 'garden centres', d.geom_type.value_counts().to_dict())
