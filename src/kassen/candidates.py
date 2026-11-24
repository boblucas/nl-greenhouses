"""Candidate footprints for visual labelling in one province.

A  register: BAG pand overlapping a TOP10NL 'kas, warenhuis' polygon or an OSM greenhouse (building or landuse)
C  register-only: TOP10NL / OSM greenhouse polygons with no BAG pand overlap (non-BAG or demolished)
B  random: BAG pand >= 50 m2 outside the registers, without woonfunctie (recall of the registers)
"""
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Polygon

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'data' / 'sources'


def osm_polygons(path):
    rows = []
    for e in json.load(open(path))['elements']:
        tags = e.get('tags', {})
        kind = 'osm_building' if tags.get('building') == 'greenhouse' else 'osm_landuse'
        if e['type'] == 'way' and len(e.get('geometry', [])) >= 4:
            rows.append((f"w{e['id']}", kind, Polygon([(p['lon'], p['lat']) for p in e['geometry']])))
        elif e['type'] == 'relation':
            for m in e.get('members', []):
                if m.get('role') == 'outer' and len(m.get('geometry', [])) >= 4:
                    rows.append((f"r{e['id']}", kind, Polygon([(p['lon'], p['lat']) for p in m['geometry']])))
    g = gpd.GeoDataFrame(rows, columns=['src_id', 'source', 'geometry'], crs=4326).to_crs(28992)
    g['geometry'] = g.buffer(0)
    return g


def build(seed=0, n_random=600):
    prov = gpd.read_file(SRC / 'gelderland.gpkg').to_crs(28992).geometry.iloc[0]
    top = gpd.read_parquet(SRC / 'top10_gebouw_gelderland.parquet')
    top = top[top.typegebouw.fillna('').str.split('|').apply(lambda v: 'kas, warenhuis' in v) & top.intersects(prov)]   # not 'kasteel'
    top = gpd.GeoDataFrame({'src_id': 't' + top.lokaal_id.astype(str), 'source': 'top10'}, geometry=top.geometry.values, crs=28992)
    osm = osm_polygons(SRC / 'osm_greenhouse_gelderland.json')
    osm = osm[osm.intersects(prov)]
    reg = pd.concat([top, osm], ignore_index=True)
    pand = gpd.read_parquet(SRC / 'bag_pand_gelderland.parquet')
    pand = pand[pand.intersects(prov)]

    # A: overlap with any register polygon (>= 20 % of the pand or >= 50 m2)
    j = gpd.overlay(pand[['identificatie', 'geometry']], reg[['source', 'geometry']], keep_geom_type=True)
    j['ov'] = j.area
    ov = j.groupby('identificatie').agg(ov=('ov', 'sum'), sources=('source', lambda s: ','.join(sorted(set(s)))))
    pand = pand.join(ov, on='identificatie')
    hit = pand.ov.notna() & ((pand.ov >= 0.2 * pand.area) | (pand.ov >= 50))
    a = pand[hit].assign(group='A')
    # C: register polygons not covered by BAG (> 50 % of their area outside every pand)
    covered = gpd.overlay(reg, pand[['geometry']], keep_geom_type=True)
    covered = covered.assign(a=covered.area).groupby('src_id').a.sum()
    reg['bag_frac'] = reg.src_id.map(covered).fillna(0) / reg.area
    c = reg[(reg.bag_frac < 0.5) & (reg.area >= 20)].drop_duplicates('src_id').assign(group='C')
    # B: random non-residential pand outside the registers
    rest = pand[~hit & pand.ov.isna() & (pand.area >= 50) & ~pand.gebruiksdoel.fillna('').str.contains('woon')]
    rng = np.random.default_rng(seed)
    b = rest.iloc[rng.choice(len(rest), n_random, replace=False)].assign(group='B')

    a = a.assign(case='A' + a.identificatie.str[-10:], src_id=a.identificatie, source=a.sources)
    b = b.assign(case='B' + b.identificatie.str[-10:], src_id=b.identificatie, source='bag_random')
    c = c.assign(case='C' + c.src_id.str[:11])
    cols = ['case', 'group', 'src_id', 'source', 'bouwjaar', 'status', 'gebruiksdoel', 'geometry']
    out = gpd.GeoDataFrame(pd.concat([d.reindex(columns=cols) for d in (a, b, c)], ignore_index=True), crs=28992)
    out['area_m2'] = out.area.round(1)
    out['x'], out['y'] = out.centroid.x.round(1), out.centroid.y.round(1)
    print(out.group.value_counts(), out.groupby('group').area_m2.sum() / 1e4, f'{len(rest)} pand in the random frame')
    return out, len(rest)


if __name__ == '__main__':
    out, frame = build()
    out.to_parquet(ROOT / 'data' / 'candidates_gelderland.parquet')
    (ROOT / 'data' / 'candidates_meta.json').write_text(json.dumps({'random_frame_size': frame, 'seed': 0}))
