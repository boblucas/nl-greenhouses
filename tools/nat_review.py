"""National review set: objects >= 1000 m2 whose classifier score is in the uncertain band go to 3 blind agent votes.

python tools/nat_review.py [--lo 0.25] [--hi 0.95] [--sheets]
In: data/product/nl_v4_detections.parquet + nl_v4_scores.parquet. Garden centres (OSM) are excluded.
Out: data/audit/n1/items.parquet (item, oid, m2, p, province, geometry) [+ item_NNNNN.jpg sheets, remote 8 cm detail],
     data/audit/n1_assign.json (3 passes x parts of ~115 items, separately shuffled).
"""
import json
import os
import random
import sys

import geopandas as gpd
import numpy as np

sys.path.insert(0, 'src')
from kassen.remote import hybrid_reader  # noqa: E402
from kassen.reviewsheets import render_v2  # noqa: E402

LO = float(sys.argv[sys.argv.index('--lo') + 1]) if '--lo' in sys.argv else 0.25
HI = float(sys.argv[sys.argv.index('--hi') + 1]) if '--hi' in sys.argv else 0.95
det = gpd.read_parquet('data/product/nl_v4_detections.parquet')
sc = gpd.pd.read_parquet('data/product/nl_v4_scores.parquet').set_index('oid')
d = det.loc[sc.index].assign(p=sc.p)
band = d[(d.p >= LO) & (d.p < HI) & ~d.garden_centre]
it = band.sample(frac=1, random_state=21).reset_index().rename(columns={'index': 'oid'})
it['item'] = np.arange(len(it))
it['m2'] = it.area_m2
os.makedirs('data/audit/n1', exist_ok=True)
it[['item', 'oid', 'm2', 'p', 'province', 'geometry']].to_parquet('data/audit/n1/items.parquet')
k = int(np.ceil(len(it) / 115))
assign = {}
for j, P in enumerate('ABC'):
    s = list(range(len(it)))
    random.Random(100 + j).shuffle(s)
    assign[P] = [s[i::k] for i in range(k)]
json.dump(assign, open('data/audit/n1_assign.json', 'w'))
print(f'scored {len(d)}; band [{LO},{HI}) {((d.p >= LO) & (d.p < HI)).sum()}, minus garden centres -> {len(it)} items; '
      f'{k} parts per pass ({3 * k} agents)')
print(it.groupby('province').size().to_dict())
if '--sheets' in sys.argv:
    print(render_v2(it[['item', 'm2', 'geometry']], 'data/audit/n1', workers=16, reader=hybrid_reader), 'sheets')
