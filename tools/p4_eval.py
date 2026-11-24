"""Evaluate the national audit p4 (random samples of model-decided objects, 3 blind agent votes each).

python tools/p4_eval.py -> per-stratum rates (Wilson 95 % CI), corrected national area, data/product/accuracy.json
Truth = agent majority on 'glass greenhouse in use' (docs/LABELS_V3.md); mixed areas (clean majority false) reported
separately. Note: agent majority itself agrees with gold at ~0.99 F1 on >= 1000 m2 (fresh-vote test), so these rates
carry that small label error too.
"""
import glob
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (round(c - h, 3), round(c + h, 3))


it = gpd.read_parquet('data/audit/p4/items.parquet').set_index('item')
v = pd.concat([pd.read_json(f, lines=True).assign(ps=Path(f).stem.split('_')[1]) for f in sorted(glob.glob('labels/audit/p4_*_part*.jsonl'))])
v = v.drop_duplicates(['item', 'ps'], keep='last')
v['clean'] = v.clean.fillna(False).astype(bool)
v['y'] = (v.clean & v['class'].eq('glass_greenhouse') & v.covered.eq(1) & v.changed.ne('removed')
          & ~v.inside.isin(['weeds', 'junk_storage'])).astype(int)
g = v.groupby('item')
t = it.join(pd.DataFrame({'n': g.size(), 'yv': g.y.sum(), 'cv': g.clean.sum()}))
t = t[t.n == 3]
t['truth'] = t.yv >= 2
t['mixed'] = t.cv <= 1
t['unanimous'] = t.yv.isin([0, 3])
rows, acc = [], {}
for s, x in t.groupby('stratum'):
    k, n = int(x.truth.sum()), len(x)
    aw = (x.truth * x.m2).sum() / x.m2.sum()
    rows.append(dict(stratum=s, n=n, population=int(x.stratum_n.iloc[0]), pop_ha=round(x.stratum_ha.iloc[0]),
                     glass_in_use=k, rate=round(k / n, 3), ci95=wilson(k, n), area_rate=round(aw, 3),
                     mixed=int(x.mixed.sum()), unanimous=round(x.unanimous.mean(), 3)))
r = pd.DataFrame(rows).set_index('stratum')
print(r.to_string())
names = {'S1': 'precision >=1000 m2 model-positive (p>=0.95)', 'S2': 'hidden positives >=1000 m2 model-negative (p<0.25)',
         'S3': 'precision 500-1000 m2 model-positive (p>=0.5)', 'S4': 'hidden positives 500-1000 m2 model-negative (p<0.5)'}
for s, x in r.iterrows():
    acc[s] = {'what': names[s], 'n': int(x.n), 'rate': float(x.rate), 'ci95': list(x.ci95), 'area_rate': float(x.area_rate),
              'population': int(x.population)}
# corrected national area (NL, no garden centres): model-decided strata x area-weighted rate + agent-decided band
prod = gpd.read_parquet('data/product/nl_glass_greenhouses_2026.parquet')
prod = prod[~prod.garden_centre]
band = prod[(prod.review == 'n1') & (prod.status == 'ok') & prod.glass_in_use].area_m2.sum() / 1e4
est = band + sum(r.loc[s, 'pop_ha'] * r.loc[s, 'area_rate'] for s in r.index)
naive = prod[(prod.status == 'ok') & prod.glass_in_use].area_m2.sum() / 1e4
acc['national_ha'] = {'product': round(naive), 'audit_corrected': round(est), 'cbs_2025_cultivated_glass': 10029}
print(f"national glass in use (NL, no garden centres): product {naive:,.0f} ha, audit-corrected {est:,.0f} ha, CBS 2025 10,029 ha")
Path('data/product').mkdir(exist_ok=True)
json.dump(acc, open('data/product/accuracy.json', 'w'), indent=1)
