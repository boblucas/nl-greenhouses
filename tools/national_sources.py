"""National greenhouse registers: TOP10NL 'kas, warenhuis' (paged per province bbox, parallel) and OSM greenhouses."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from kassen.sources import DATA, top10_gebouw

prov = gpd.read_file(DATA / 'provincies.json').to_crs(28992)
out = DATA / 'top10_parts'
out.mkdir(exist_ok=True)


def one(r):
    f = out / f'{r.naam}.parquet'
    if not f.exists():
        g = top10_gebouw(r.geometry.bounds, f)
    g = gpd.read_parquet(f)
    return g[g.typegebouw.fillna('').str.split('|').apply(lambda v: 'kas, warenhuis' in v)]


if sys.argv[1] == 'top10':
    with ThreadPoolExecutor(6) as p:
        parts = list(p.map(one, [r for r in prov.itertuples()]))
    k = gpd.GeoDataFrame(pd.concat(parts), crs=28992).drop_duplicates('lokaal_id')
    k.to_parquet(DATA / 'top10_kas_nl.parquet')
    print(len(k), round(k.area.sum() / 1e4), 'ha')
elif sys.argv[1] == 'osm':
    q = '''[out:json][timeout:900];
area["ISO3166-1"="NL"]["admin_level"="2"]->.a;
(way["building"="greenhouse"](area.a); relation["building"="greenhouse"](area.a););
out geom;'''
    r = requests.post('https://overpass.kumi.systems/api/interpreter', data={'data': q}, timeout=1200,
                      headers={'User-Agent': 'kassen-research'})
    r.raise_for_status()
    (DATA / 'osm_greenhouse_nl.json').write_text(r.text)
    print(len(json.loads(r.text)['elements']))
