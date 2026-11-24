"""Greenhouses with PV on the roof (Bob 2026-11-18: they count). Candidates the product does not count as glass in use:
(a) PV area (nl-rooftop-pv 2026 buildings, joined via BAG ids) >= 20 % of the object, or (b) agents labelled the object
'other' and their notes mention PV and greenhouse / glass.

python tools/pv_review.py [--sheets] -> data/audit/pv1/items.parquet (item, oid, m2, pv_share, why, geometry) + sheets
(WMS 8 cm detail: fast; fine for review), data/audit/pv1_parts.json (screening: 1 vote, parts of ~120).
"""
import json
import os
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
from kassen.paths import WORK  # noqa: E402

sys.path.insert(0, 'src')
from kassen.remote import wms_reader  # noqa: E402
from kassen.reviewsheets import render_v2  # noqa: E402

d = gpd.read_parquet('data/product/nl_glass_greenhouses_2026.parquet')
b = pd.read_parquet(os.environ.get('KASSEN_PV_BUILDINGS', WORK / 'sources' / 'pv_buildings.parquet'), columns=['pand_id', 'pv_area_m2'])
b = b[b.pv_area_m2.fillna(0) > 0]
pv = dict(zip(b.pand_id.astype(str).str.zfill(16), b.pv_area_m2))
d['pv_share'] = [min(1.5, sum(pv.get(i, 0) for i in s.split()) / a) if isinstance(s, str) and s else 0.0
                 for s, a in zip(d.bag_ids, d.area_m2)]
txt = d.notes.fillna('').str.lower()
neg = (d.status == 'ok') & ~d.glass_in_use
ca = neg & (d.pv_share >= 0.2)
cb = (d.agent_class == 'other') & txt.str.contains(r'\bpv\b|solar|photovolt') & txt.str.contains(r'greenhouse|glasshouse|glass')
c = d[ca | cb].copy()
c['why'] = np.where(ca[ca | cb] & cb[ca | cb], 'pv_data+notes', np.where(ca[ca | cb], 'pv_data', 'notes'))
c = c.sample(frac=1, random_state=41).reset_index(drop=True)
c['item'] = np.arange(len(c))
c['m2'] = c.area_m2
os.makedirs('data/audit/pv1', exist_ok=True)
c[['item', 'oid', 'm2', 'pv_share', 'why', 'p_classifier', 'in_register', 'geometry']].to_parquet('data/audit/pv1/items.parquet')
k = int(np.ceil(len(c) / 120))
json.dump([list(range(len(c)))[i::k] for i in range(k)], open('data/audit/pv1_parts.json', 'w'))
print(len(c), 'candidates;', c.why.value_counts().to_dict(), f'{c.m2.sum() / 1e4:.0f} ha; {k} screening parts')
if '--sheets' in sys.argv:
    print(render_v2(c[['item', 'm2', 'geometry']], 'data/audit/pv1', workers=12, reader=wms_reader), 'sheets')
