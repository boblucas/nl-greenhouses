"""National precision / recall audit p4: random sample of objects the model decided on its own (outside the review band),
3 blind agent votes each (docs/LABELS_V3.md). Garden centres excluded.

python tools/p4_sample.py [--sheets]
Strata (simple random sample within each): S1 >= 1000 m2, p >= 0.95 (model: glass in use) n 125; S2 >= 1000 m2, p < 0.25
(model: not) n 50; S3 500-1000 m2, p >= 0.5 n 75; S4 500-1000 m2, p < 0.5 n 50.
Out: data/audit/p4/items.parquet (item, oid, stratum, m2, p, geometry, stratum_n = population size), sheets,
     data/audit/p4_assign.json (3 passes x 3 parts).
"""
import json
import os
import random
import sys

import geopandas as gpd
import numpy as np
import pandas as pd

sys.path.insert(0, 'src')
from kassen.remote import hybrid_reader  # noqa: E402
from kassen.reviewsheets import render_v2  # noqa: E402

det = gpd.read_parquet('data/product/nl_v4_detections.parquet')
sc = pd.read_parquet('data/product/nl_v4_scores.parquet').set_index('oid')
d = det.loc[sc.index].assign(p=sc.p)
d = d[~d.garden_centre & d.province.notna()]          # no garden centres, nothing outside NL
big, mid = d.area_m2 >= 1000, (d.area_m2 >= 500) & (d.area_m2 < 1000)
strata = {'S1': (big & (d.p >= 0.95), 125), 'S2': (big & (d.p < 0.25), 50),
          'S3': (mid & (d.p >= 0.5), 75), 'S4': (mid & (d.p < 0.5), 50)}
parts = []
for k, (m, n) in strata.items():
    pop = d[m]
    parts.append(pop.sample(n=min(n, len(pop)), random_state=31).assign(stratum=k, stratum_n=len(pop),
                                                                       stratum_ha=pop.area_m2.sum() / 1e4))
s = gpd.GeoDataFrame(pd.concat(parts), crs=28992).sample(frac=1, random_state=32).reset_index().rename(columns={'index': 'oid'})
s['item'] = np.arange(len(s))
s['m2'] = s.area_m2
os.makedirs('data/audit/p4', exist_ok=True)
s[['item', 'oid', 'stratum', 'stratum_n', 'stratum_ha', 'm2', 'p', 'province', 'geometry']].to_parquet('data/audit/p4/items.parquet')
assign = {}
for j, P in enumerate('ABC'):
    o = list(range(len(s)))
    random.Random(200 + j).shuffle(o)
    assign[P] = [o[i::3] for i in range(3)]
json.dump(assign, open('data/audit/p4_assign.json', 'w'))
print(len(s), 'items;', s.groupby('stratum').agg(n=('item', 'size'), pop=('stratum_n', 'first'), pop_ha=('stratum_ha', 'first')).round(0).to_dict('index'))
if '--sheets' in sys.argv:
    print(render_v2(s[['item', 'm2', 'geometry']], 'data/audit/p4', workers=16, reader=hybrid_reader), 'sheets')
