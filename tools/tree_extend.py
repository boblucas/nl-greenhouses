"""Training table for the tree classifier: v3 labels (data/audit/t3_tree.csv + g3_tree.csv) plus every older labelled
training object without a v3 label, as a partial label: old 'not' -> y = 0 (not a glass greenhouse in use), old
'greenhouse' -> y unknown (-1) but walk = 1 (walk-in greenhouse). Old labels: index.parquet + data/audit/relabel_d1.csv
(+ t1 relabels) + data/audit/al1_labels_d1.csv.

python tools/tree_extend.py -> data/audit/tree_v3x.csv
"""
import numpy as np
import pandas as pd
from kassen.paths import TRAIN  # noqa: E402

t3, g3 = pd.read_csv('data/audit/t3_tree.csv'), pd.read_csv('data/audit/g3_tree.csv')
idx = pd.read_parquet(TRAIN / 'objcls' / 'index.parquet')
idx = idx[idx.split == 'train']
rl = pd.read_csv('data/audit/relabel_d1.csv').set_index('id').new
m = idx.id.isin(rl.index)
idx.loc[m, 'y'] = rl.reindex(idx.id[m]).values
al = pd.read_csv('data/audit/al1_labels_d1.csv')
old = pd.concat([idx[['id', 'y', 'm2']], al[['id', 'y', 'm2']]], ignore_index=True)
old = old[(old.y >= 0) & ~old.id.isin(t3.id) & ~old.id.isin(g3.id)]
# garden centres / mixed objects that v3 excluded stay excluded: only ids never seen by t3 are added
seen = pd.read_parquet('data/audit/t3/items.parquet').id
old = old[~old.id.isin(seen)]
ext = pd.DataFrame({'id': old.id, 'm2': old.m2, 'y': np.where(old.y == 0, 0, -1), 'walk': np.where(old.y == 1, 1, -1)})
tree = pd.concat([t3, g3], ignore_index=True)
tree['walk'] = np.where(tree.cls.isin([0, 1]), 1, 0)
out = pd.concat([tree, ext], ignore_index=True)
out.to_csv('data/audit/tree_v3x.csv', index=False)
print(f'v3 labelled {len(tree)} (train {len(t3)}, gold {len(g3)}); added partial {len(ext)}: y=0 {(ext.y == 0).sum()}, '
      f'walk-in only {(ext.walk == 1).sum()}; m2 median {ext.m2.median():.0f}')
