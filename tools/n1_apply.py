"""National product from detector + classifier + agent review of the uncertain band (+ Bob on split votes).

python tools/n1_apply.py
In: data/product/nl_v4_detections.parquet, nl_v4_scores.parquet, data/audit/n1/items.parquet,
    labels/audit/n1_*_part*.jsonl (3 blind votes per band object), labels/audit/n1_bob.csv (optional; gh / not / mixed / ambiguous).
Out: data/audit/n1_bob_queue.csv  (band objects without a unanimous vote on clean & target -> Bob, adjudicate app)
     data/product/nl_glass_greenhouses_2026.parquet: every detected object >= 1000 m2 with
       glass_in_use (bool), decided_by (model / agents / bob), status (ok / mixed / garden_centre / ambiguous), p, votes.
Target (Bob 2026-11-16): glass greenhouse in use = glass, covered, not removed, inside not weeds / junk_storage.
"""
import glob
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

LO, HI = 0.25, 0.95
det = gpd.read_parquet('data/product/nl_v4_detections.parquet')
sc = pd.read_parquet('data/product/nl_v4_scores.parquet').set_index('oid')
d = det.loc[sc.index].assign(p=sc.p)
it = gpd.read_parquet('data/audit/n1/items.parquet').set_index('item')
v = pd.concat([pd.read_json(f, lines=True).assign(ps=Path(f).stem.split('_')[1]) for f in sorted(glob.glob('labels/audit/n1_*_part*.jsonl'))])
v = v.drop_duplicates(['item', 'ps'], keep='last')
v['clean'] = v.clean.fillna(False).astype(bool)
v['y'] = (v.clean & v['class'].eq('glass_greenhouse') & v.covered.eq(1) & v.changed.ne('removed')
          & ~v.inside.isin(['weeds', 'junk_storage'])).astype(int)
g = v.groupby('item')
t = pd.DataFrame({'n': g.size(), 'yv': g.y.sum(), 'cv': g.clean.sum(),
                  'votes': g.apply(lambda x: ' | '.join(f"{r.ps}: {'clean' if r.clean else 'MIXED'} {r['class']} cov={r.covered} "
                                                        f"in={r.inside} ch={r.changed}: {r.note}" for _, r in x.iterrows()))})
t['unanimous'] = (t.n == 3) & t.yv.isin([0, 3]) & t.cv.isin([0, 3])
t['y'] = (t.yv * 2 > t.n).astype(int)
t['mixed'] = t.cv * 2 < t.n
t['oid'] = it.oid.reindex(t.index).values
bob = Path('labels/audit/n1_bob.csv')
b = pd.read_csv(bob).drop_duplicates('item', keep='last').set_index('item').label.replace(
    {'greenhouse': 'gh', 'partial': 'mixed'}) if bob.exists() else pd.Series(dtype=str)
q = t[(t.n == 3) & ~t.unanimous & ~t.index.isin(b.index)]
pd.DataFrame({'item': q.index, 'votes': q.yv.astype(str) + '/3 glass-in-use, clean ' + q.cv.astype(str) + '/3',
              'notes': q.votes}).to_csv('data/audit/n1_bob_queue.csv', index=False)
# product
big = d[d.area_m2 >= 1000].copy()
big['glass_in_use'] = big.p >= 0.5
big['decided_by'] = 'model'
big['status'] = np.where(big.garden_centre, 'garden_centre', 'ok')
big['votes'] = ''
done = t[t.n == 3]
ag = done.set_index('oid')
idx = ag.index.intersection(big.index)
big.loc[idx, 'glass_in_use'] = ag.loc[idx, 'y'].astype(bool).values
big.loc[idx, 'decided_by'] = 'agents'
big.loc[idx, 'status'] = np.where(ag.loc[idx, 'mixed'], 'mixed', 'ok')
big.loc[idx, 'votes'] = ag.loc[idx, 'yv'].astype(str).values
for item, lab in b.items():
    oid = it.oid.get(item)
    if oid in big.index:
        big.loc[oid, 'decided_by'] = 'bob'
        big.loc[oid, 'glass_in_use'] = lab == 'gh'
        big.loc[oid, 'status'] = {'mixed': 'mixed', 'ambiguous': 'ambiguous'}.get(lab, 'ok')
pending = big.p.between(LO, HI, inclusive='left') & ~big.garden_centre & ~big.index.isin(ag.index)
big.loc[pending, 'decided_by'] = 'pending'
Path('data/product').mkdir(exist_ok=True)
big.to_parquet('data/product/nl_glass_greenhouses_2026.parquet')
ok = big[(big.status == 'ok') & big.glass_in_use]
print(f'band objects voted {len(done)} / {len(it)}; unanimous {done.unanimous.mean():.3f}; mixed {int(done.mixed.sum())}; '
      f'Bob queue {len(q)}; Bob decided {len(b)}; pending (no votes yet) {int(pending.sum())}')
print(f'objects >= 1000 m2: {len(big):,}; glass greenhouse in use: {len(ok):,} objects, {ok.area_m2.sum() / 1e4:,.0f} ha; '
      f'mixed (to split) {int((big.status == "mixed").sum())} / {big[big.status == "mixed"].area_m2.sum() / 1e4:,.0f} ha; '
      f'garden centres {int(big.garden_centre.sum())}')
cbs = {r['RegioS'].strip(): r['TuinbouwOnderGlas_6'] / 100 for r in __import__('json').load(open('data/sources/cbs_80780_2025.json'))['value']}
pv = {'Groningen': 'PV20', 'Fryslân': 'PV21', 'Drenthe': 'PV22', 'Overijssel': 'PV23', 'Flevoland': 'PV24', 'Gelderland': 'PV25',
      'Utrecht': 'PV26', 'Noord-Holland': 'PV27', 'Zuid-Holland': 'PV28', 'Zeeland': 'PV29', 'Noord-Brabant': 'PV30', 'Limburg': 'PV31'}
s = ok.groupby('province').area_m2.agg(['size', 'sum'])
s = s.assign(ha=(s['sum'] / 1e4).round(0), cbs_ha_2025=[round(cbs.get(pv.get(k, ''), np.nan)) for k in s.index])
s['ratio'] = (s.ha / s.cbs_ha_2025).round(2)
print(s[['size', 'ha', 'cbs_ha_2025', 'ratio']].to_string())
print(f"NL: {ok.area_m2.sum() / 1e4:,.0f} ha vs CBS 2025 cultivated glass {cbs['NL01']:,.0f} ha")
