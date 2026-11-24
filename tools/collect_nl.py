"""Merge the national per-tile detections into one polygon layer.

python tools/collect_nl.py $KASSEN_WORK/pred/v4_nl data/product/nl_v4_detections.parquet
Polygons are clipped at 1 km tile borders; only polygons within 0.3 m of their tile edge are unioned (0.2 m snap).
Columns: area_m2, p_mean (area-weighted detector probability), province, in_register (share of area on TOP10NL
'kas, warenhuis' / OSM building=greenhouse), garden_centre (OSM shop=garden_centre: >= 30 % inside a polygon or
representative point within 75 m of a point).
"""
import glob
import re
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

sys.path.insert(0, 'src')
from kassen.candidates import osm_polygons  # noqa: E402
from kassen.store import write_parts  # noqa: E402

PRED, OUT = sys.argv[1], Path(sys.argv[2])
parts = []
for f in sorted(glob.glob(f'{PRED}/*.parquet')):
    d = gpd.read_parquet(f)
    if len(d):
        x, y = map(int, re.search(r'(\d+)_(\d+)\.parquet$', f).groups())
        parts.append(d.assign(tx=x, ty=y))
g = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=28992)
b = g.bounds
edge = ((b.minx - g.tx < 0.3) | (b.miny - g.ty < 0.3) | (g.tx + 1000 - b.maxx < 0.3) | (g.ty + 1000 - b.maxy < 0.3)).values
g['pa'] = g.p_mean * g.area
inner, border = g[~edge], g[edge]
merged = gpd.GeoDataFrame(geometry=list(border.buffer(0.2).union_all().buffer(-0.2).geoms), crs=28992)
j = gpd.sjoin(border[['pa', 'geometry']].assign(a=border.area), merged, predicate='intersects')
agg = j.groupby('index_right')[['pa', 'a']].sum()
merged['p_mean'] = (agg.pa / agg.a).reindex(merged.index).values
out = gpd.GeoDataFrame(pd.concat([inner[['p_mean', 'geometry']], merged], ignore_index=True), crs=28992)
out = out[out.area >= 20].reset_index(drop=True)
out['area_m2'] = out.area
rp = out.representative_point()
prov = gpd.read_file('data/sources/provincies.json').to_crs(28992)
pj = gpd.sjoin(gpd.GeoDataFrame(geometry=rp, crs=28992), prov[['naam', 'geometry']], predicate='within')
out['province'] = pj[~pj.index.duplicated()].naam.reindex(out.index).values
reg = pd.concat([gpd.read_parquet('data/sources/top10_kas_nl.parquet')[['geometry']],
                 osm_polygons('data/sources/osm_greenhouse_nl.json')[['geometry']]], ignore_index=True)
reg = gpd.GeoDataFrame(reg, crs=28992)
ov = gpd.overlay(out.reset_index()[['index', 'geometry']], gpd.GeoDataFrame(geometry=[reg.union_all()], crs=28992),
                 keep_geom_type=True)
out['in_register'] = (ov.set_index('index').area.groupby(level=0).sum().reindex(out.index).fillna(0) / out.area).values
gc = gpd.read_parquet('data/sources/osm_garden_centre_nl.parquet')
ovg = gpd.overlay(out.reset_index()[['index', 'geometry']], gc[gc.geom_type != 'Point'][['geometry']], keep_geom_type=True)
inpoly = set(ovg[ovg.area >= 0.3 * out.area.reindex(ovg['index']).values]['index'])
near = set(gpd.sjoin_nearest(gpd.GeoDataFrame(geometry=rp, crs=28992).reset_index(),
                             gc[gc.geom_type == 'Point'][['geometry']], max_distance=75)['index'])
out['garden_centre'] = out.index.isin(inpoly | near)
OUT.parent.mkdir(parents=True, exist_ok=True)
write_parts(out, OUT)                          # directory of parts < 90 MB if large (kassen.store)
a = out.area_m2
print(f'{len(g)} tile polygons ({edge.sum()} at tile edges) -> {len(out)} objects, {a.sum() / 1e4:,.0f} ha; '
      f'>= 1000 m2: {(a >= 1000).sum():,} / {a[a >= 1000].sum() / 1e4:,.0f} ha; garden centres {out.garden_centre.sum()}')
print(out[a >= 1000].groupby('province').area_m2.agg(['size', 'sum']).assign(ha=lambda d: (d['sum'] / 1e4).round(0))[['size', 'ha']])
