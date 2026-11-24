"""Evaluate the target 'glass greenhouse in use' (Bob 2026-11-16) on the v3 gold set (data/audit/g3_tree.csv).

python tools/gold_v3_eval.py <pred_dir> --cnn runs/<objcls run> [--min 1000] [--list]
Gold objects >= MIN m2, not at a sample-tile edge, clean, not ambiguous, not a garden centre (tools/v3_consensus.py).
Detected = detector covers >= 50 % of the object; kept = classifier p >= thr (mean over s*_test.parquet seeds).
Also lists how many gold objects are excluded and why.
"""
import glob
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd

PRED = Path(sys.argv[1])
MIN = float(sys.argv[sys.argv.index('--min') + 1]) if '--min' in sys.argv else 1000.0
CDIR = sys.argv[sys.argv.index('--cnn') + 1]
it = gpd.read_parquet('data/audit/c1_items.parquet')
it['m2'] = it.area
rp = it.geometry.representative_point()
tx, ty = rp.x // 1000 * 1000, rp.y // 1000 * 1000
b = it.geometry.bounds
it['edge'] = ((b.minx - tx < 1) | (b.miny - ty < 1) | (tx + 1000 - b.maxx < 1) | (ty + 1000 - b.maxy < 1)).values
it['id'] = 'gold_' + it['item'].astype(str)
tree = pd.read_csv('data/audit/g3_tree.csv').set_index('id')
big = it[(it.m2 >= MIN) & ~it.edge]
g = big[big.id.isin(tree.index)].copy()
print(f'gold >= {MIN:.0f} m2 no edge: {len(big)}; evaluated {len(g)}; excluded {len(big) - len(g)} '
      f'(mixed / ambiguous / garden centre / no_data)')
g['y'] = tree.y.reindex(g.id).values
split = pd.read_csv('data/audit/s1/tile_split.csv')
test = split[split.half == 'test']
pred = gpd.GeoDataFrame(pd.concat([gpd.read_parquet(PRED / f'{x}_{y}.parquet') for x, y in test[['x', 'y']].values
                                   if (PRED / f'{x}_{y}.parquet').exists()], ignore_index=True), crs=28992)
g['det'] = (g.intersection(pred.union_all()).area / g.area) >= 0.5
fs = glob.glob(f'{CDIR}/s*_test.parquet')
p = pd.concat([pd.read_parquet(f) for f in fs]).groupby('id').p.mean()
g['p'] = p.reindex(g.id).values
print(f'positives {int(g.y.sum())}, negatives {int((1 - g.y).sum())}; detector covers {int(g[g.y == 1].det.sum())} positives; '
      f'seeds {len(fs)}; missing scores {int(g.p.isna().sum())}')
for thr in [0.3, 0.4, 0.5, 0.6, 0.7]:
    keep = g.det & (g.p >= thr)
    tp, fp, fn = int((keep & (g.y == 1)).sum()), int((keep & (g.y == 0)).sum()), int((~keep & (g.y == 1)).sum())
    P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    print(f'  thr {thr}: TP {tp} FP {fp} FN {fn}  P {P:.3f} R {R:.3f} F1 {2 * P * R / max(P + R, 1e-9):.3f}')
if '--list' in sys.argv:
    keep = g.det & (g.p >= 0.5)
    e = g[(keep & (g.y == 0)) | (~keep & (g.y == 1))]
    print(e.assign(err=e.y.map({0: 'FP', 1: 'FN'}))[['err', 'item', 'm2', 'p']].round(3).to_string(index=False))
g.drop(columns='geometry').to_parquet(f'{CDIR}/gold_v3_scores.parquet')
