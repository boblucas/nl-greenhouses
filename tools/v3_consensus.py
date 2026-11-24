"""Consensus of v3 hierarchical votes (docs/LABELS_V3.md) -> training / evaluation table.

python tools/v3_consensus.py g3   gold: labels/audit/g3_*.jsonl on data/audit/c1_items.parquet (ids gold_<item>)
python tools/v3_consensus.py t3   training: labels/audit/t3_*.jsonl on data/audit/t3/items.parquet
Out: data/audit/<round>_tree.csv (id, m2, y, cls, covered, inside, changed, clean, n, y_votes, unanimous)
     data/audit/<round>_disputed.csv (items without a clear majority on clean / y; t3: also 2-vote splits -> tiebreak)
y = glass greenhouse in use: glass_greenhouse, covered, not removed, inside not weeds / junk_storage (Bob 2026-11-16).
Bob's decisions in labels/audit/<round>_bob.csv (item, label in {gh, not, mixed}) override.
"""
import glob
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

R = sys.argv[1]
CLS = ['glass_greenhouse', 'plastic_greenhouse', 'low_cover', 'rain_cover_netting', 'other']
INSIDE = ['crop', 'empty_clean', 'bare_soil', 'weeds', 'junk_storage', 'not_visible']
CHANGED = ['same', 'new', 'removed', 'unclear', 'recovered']
if R == 'g3':
    it = gpd.read_parquet('data/audit/c1_items.parquet')
    it['id'] = 'gold_' + it['item'].astype(str)
else:
    it = gpd.read_parquet(f'data/audit/{R}/items.parquet')
it['m2'] = it.area
v = pd.concat([pd.read_json(f, lines=True).assign(p=Path(f).stem.split('_')[1]) for f in sorted(glob.glob(f'labels/audit/{R}_*.jsonl'))])
v = v.drop_duplicates(['item', 'p'], keep='last')
v['clean'] = v.clean.fillna(False).astype(bool)
v['yv'] = (v.clean & v['class'].eq('glass_greenhouse') & v.covered.eq(True) & v.changed.ne('removed')
           & ~v.inside.isin(['weeds', 'junk_storage'])).astype(int)


def mode(s):
    s = s.dropna()
    if len(s) == 0:
        return np.nan
    c = s.value_counts()
    return c.index[0] if (len(c) == 1 or c.iloc[0] > c.iloc[1]) else np.nan   # ties -> NaN


g = v.groupby('item')
t = pd.DataFrame({'n': g.size(), 'clean_votes': g.clean.sum(), 'y_votes': g.yv.sum()})
t['clean'] = t.clean_votes * 2 > t.n
c = v[v.clean]
if R != 'g3':      # training: ragged fragments (no_data) inside fields / PV / roofs are useful negatives -> other
    c = c.assign(**{'class': c['class'].replace({'no_data': 'other'})})
t['cls'] = c.groupby('item')['class'].agg(mode)
w = c[c['class'].isin(CLS[:2])]
for f in ['covered', 'inside', 'changed', 'broken', 'roof']:
    t[f] = w.groupby('item')[f].agg(mode)
t['changed'] = t.changed.fillna(c.groupby('item').changed.agg(mode))
t['y'] = (t.y_votes * 2 > t.n).astype(int)
t['unanimous'] = (t.y_votes.isin([0]) | t.y_votes.eq(t.n)) & (t.clean_votes.isin([0]) | t.clean_votes.eq(t.n))
t['split_tie'] = (t.y_votes * 2 == t.n) | (t.clean_votes * 2 == t.n)
bob = Path(f'labels/audit/{R}_bob.csv')
if bob.exists():
    b = pd.read_csv(bob).drop_duplicates('item', keep='last').set_index('item').label
    b = b.replace({'greenhouse': 'gh', 'partial': 'mixed'})          # adjudicate app keys g / p / n
    b = b[b.index.isin(t.index) & b.isin(['gh', 'not', 'mixed', 'ambiguous'])]
    t.loc[b.index, 'clean'] = ~b.isin(['mixed', 'ambiguous'])             # ambiguous: excluded like mixed areas
    t.loc[b.index, 'y'] = (b == 'gh').astype(int)
    t.loc[b.index, 'split_tie'] = False
    t.loc[b.index, 'unanimous'] = True
    print('Bob decided', len(b))
t = t.join(it.set_index('item')[['id', 'm2']])
enc = lambda s, L: s.map({k: i for i, k in enumerate(L)})
out = pd.DataFrame({'id': t.id, 'm2': t.m2.round(1), 'y': t.y, 'cls': enc(t.cls, CLS), 'covered': t.covered.astype(float),
                    'inside': enc(t.inside, INSIDE), 'changed': enc(t.changed, CHANGED), 'clean': t.clean, 'n': t.n,
                    'y_votes': t.y_votes, 'unanimous': t.unanimous})
# garden centres (OSM shop=garden_centre: >= 30 % inside a polygon or point within 75 m) are excluded (Bob 2026-11-16)
gc = gpd.read_parquet('data/sources/osm_garden_centre_nl.parquet')
geo = gpd.GeoDataFrame(t[['id']], geometry=it.set_index('item').geometry.reindex(t.index).values, crs=28992)
ov = gpd.overlay(geo.reset_index(), gc[gc.geom_type != 'Point'][['geometry']], keep_geom_type=True)
inpoly = set(ov[ov.area >= 0.3 * geo.area.reindex(ov['item']).values]['item'])
near = set(gpd.sjoin_nearest(geo.assign(geometry=geo.representative_point()).reset_index(), gc[gc.geom_type == 'Point'][['geometry']],
                             max_distance=75).item)
out['garden_centre'] = out.index.isin(inpoly | near)
print('garden centres excluded:', int(out.garden_centre.sum()))
out[out.clean & out.cls.notna() & ~out.garden_centre].drop(columns=['clean', 'garden_centre']).to_csv(f'data/audit/{R}_tree.csv', index=False)
dis = t[(t.split_tie | (~t.unanimous & (t.n == 2))) if R != 'g3' else ~t.unanimous]
dis = dis.join(v.groupby('item').apply(lambda x: ' | '.join(f"{r.p}: clean={r.clean} {r['class']} cov={r.covered} "
                                                                    f"in={r.inside} ch={r.changed}: {r.note}" for _, r in x.iterrows())).rename('votes'))
dis[['id', 'm2', 'n', 'clean_votes', 'y_votes', 'votes']].to_csv(f'data/audit/{R}_disputed.csv')
full = t[t.n >= (3 if R == 'g3' else 2)]
print(f'{R}: items {len(t)} (fully voted {len(full)}); clean {t.clean.mean():.3f}; y=1 {t.y[t.clean].mean():.3f} of clean; '
      f'unanimous (clean & y) {full.unanimous.mean():.3f}; disputed {len(dis)} (>=1000 m2: {(dis.m2 >= 1000).sum()})')
print('classes:', t[t.clean].cls.value_counts().to_dict())
