"""Decision model for buffer-tank detections: logistic regression on shape features (tools/tank_shape.py) + distance to
the nearest greenhouse, fitted on the 150 audited objects (labels/audit/tk1_part0.jsonl: 100 detections + 50 near misses).

python tools/tank_model.py -> adds p_tank (0-1) and likely_buffer (p_tank >= 0.5) to data/product/buffer_tanks.parquet
Cross-validation (5-fold x 20) on the 100 detections: precision 0.989, recall 1.000 at p >= 0.5 (distance rule <= 50 m:
0.978 / 0.989). Shape alone gives the same on this sample. Only 8 negatives among the 100: small evidence.
"""
import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

F = ['rim_ratio', 'radial_slope', 'curv_min', 'anisotropy', 'circularity', 'top_sd', 'diameter_m', 'height_m', 'log_dist']
sh = pd.read_parquet('data/product/tank_shape.parquet')
t = gpd.read_parquet('data/product/buffer_tanks.parquet').reset_index(drop=True)
t['tid'] = 'T' + t.index.astype(str)
t = t.merge(sh, on='tid', how='left')
it = gpd.read_parquet('data/audit/tk1/items.parquet')
v = pd.read_json('labels/audit/tk1_part0.jsonl', lines=True).drop_duplicates('item', keep='last')
x = it.merge(v[['item', 'kind']], on='item')
key = t.set_index(['x', 'y']).tid
x['tid'] = [key.get((a, b)) if s == 'tank' else f'N{i}' for a, b, s, i in zip(x.x, x.y, x.src, x['item'])]
x = x.merge(sh, on='tid')
for d_ in (x, t):
    d_['log_dist'] = np.log1p(d_.dist_greenhouse_m.fillna(150))
m = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)).fit(x[F], x.kind.eq('buffer_tank'))
ok = t[F].notna().all(1)
t['p_tank'] = np.nan
t.loc[ok, 'p_tank'] = m.predict_proba(t.loc[ok, F])[:, 1].round(3)
t['likely_buffer'] = t.p_tank >= 0.5
t.drop(columns=['tid', 'log_dist'] + [c for c in sh.columns if c not in ('tid',)]).to_parquet('data/product/buffer_tanks.parquet')
k = t[t.likely_buffer]
print(f'{len(t)} detections; likely buffer {len(k)} (volume {k.volume_m3.sum():,.0f} m3); vs rule <=50 m: '
      f'{int((t.likely_buffer & (t.dist_greenhouse_m > 50)).sum())} added, {int((~t.likely_buffer & (t.dist_greenhouse_m <= 50)).sum())} removed')
