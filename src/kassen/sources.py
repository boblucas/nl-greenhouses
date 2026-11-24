"""Register downloads for one province: TOP10NL buildings and OSM greenhouses."""
import json
import sys
import time
from pathlib import Path

import geopandas as gpd
import requests

DATA = Path(__file__).resolve().parents[2] / 'data' / 'sources'
RD = 'http://www.opengis.net/def/crs/EPSG/0/28992'
TOP10 = 'https://api.pdok.nl/brt/top10nl/ogc/v1/collections/gebouw_vlak/items'
OVERPASS = 'https://overpass.kumi.systems/api/interpreter'


def province(name='Gelderland'):
    g = gpd.read_file(DATA / 'provincies.json')
    return g[g.naam == name].to_crs(28992)


def top10_gebouw(bounds, out):
    """All TOP10NL gebouw_vlak in an RD bbox, paged (typegebouw is not queryable server-side)."""
    url = TOP10
    params = dict(f='json', limit=1000, bbox=','.join(map(str, bounds)), **{'bbox-crs': RD, 'crs': RD})
    feats, s = [], requests.Session()
    while url:
        for attempt in range(5):
            try:
                r = s.get(url, params=params, timeout=120)
                r.raise_for_status()
                break
            except requests.RequestException:
                time.sleep(5 * (attempt + 1))
        else:
            raise RuntimeError(url)
        d = r.json()
        feats += d['features']
        url, params = next((l['href'] for l in d['links'] if l['rel'] == 'next'), None), None
        print(len(feats), file=sys.stderr, flush=True)
    g = gpd.GeoDataFrame.from_features(feats, crs=28992)
    g.to_parquet(out)
    return g


def osm_greenhouses(name, out):
    """OSM building=greenhouse and landuse=greenhouse_horticulture inside the province."""
    q = f'''[out:json][timeout:600];
area["name"="{name}"]["admin_level"="4"]->.a;
(way["building"="greenhouse"](area.a); relation["building"="greenhouse"](area.a);
 way["landuse"="greenhouse_horticulture"](area.a); relation["landuse"="greenhouse_horticulture"](area.a););
out geom;'''
    r = requests.post(OVERPASS, data={'data': q}, timeout=900, headers={'User-Agent': 'kassen-research'})
    r.raise_for_status()
    Path(out).write_text(r.text)


if __name__ == '__main__':
    p = province()
    which = sys.argv[1]
    if which == 'top10':
        g = top10_gebouw(p.total_bounds.round(), DATA / 'top10_gebouw_gelderland.parquet')
        print(g.typegebouw.value_counts().head(30))
    elif which == 'osm':
        osm_greenhouses('Gelderland', DATA / 'osm_greenhouse_gelderland.json')
