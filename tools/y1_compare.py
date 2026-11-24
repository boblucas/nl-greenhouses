"""Compare build-year judgements of several models (labels/audit/<round>_<model>.jsonl) with each other and with BAG.

python tools/y1_compare.py [--round y1] [--models haiku sonnet opus]
first_year 'YYYY' -> photo year the current greenhouse first stands complete; '<=YYYY' -> older than / as old as YYYY.
Build-year interval per judgement: (last_absent, first_year]; '<=YYYY' -> (-inf, YYYY].
BAG check: consistent if BAG year lies in the interval with 1 year slack on each side (photos are taken in spring,
AHN dates approximate).
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--round', default='y1')
ap.add_argument('--models', nargs='+', default=['haiku', 'sonnet', 'opus'])
ap.add_argument('--skip-main', nargs='*', default=['haiku'],
                help='models whose single-run file <round>_<model>.jsonl is contaminated (labels written without seeing the '
                     'image after the per-agent image limit); only their batch files <round>_<model>_*.jsonl are used')
a = ap.parse_args()
it = pd.read_parquet(f'data/audit/{a.round}/items.parquet')


def parse(v):
    s = str(v).strip()
    if s.startswith('<='):
        return np.nan, float(s[2:6])
    try:
        return float(s[:4]), float(s[:4])
    except ValueError:
        return np.nan, np.nan


L = {}
for m in a.models:
    if m.startswith('run1_'):                           # first full run of a model (self-consistency)
        fs = [f'labels/audit/{a.round}run1_{m[5:]}.jsonl']
    else:
        fs = sorted(glob.glob(f'labels/audit/{a.round}_{m}_*.jsonl'))
    if not m.startswith('run1_') and m not in a.skip_main and Path(f'labels/audit/{a.round}_{m}.jsonl').exists():
        fs.append(f'labels/audit/{a.round}_{m}.jsonl')
    if not fs:
        continue
    v = pd.concat([pd.read_json(f, lines=True) for f in fs if Path(f).stat().st_size])
    v = v.drop_duplicates('item', keep='last').set_index('item')
    p = v.first_year.map(parse)
    v['exact'] = [x[0] for x in p]                       # NaN for '<=' judgements
    v['upper'] = [x[1] for x in p]
    v['lower'] = pd.to_numeric(v.get('last_absent'), errors='coerce')
    v['pre2016'] = v.exact.isna() | (v.exact <= 2016)    # stands in the 2016 photo
    L[m] = v
print({m: len(v) for m, v in L.items()})
bag = it.set_index('item').bag_bouwjaar_min
rows = []
for m, v in L.items():
    b = bag.reindex(v.index)
    ok = (b <= v.upper + 1) & (v.lower.isna() | (b > v.lower - 1))
    rec = b >= 2016
    rows.append(dict(model=m, n=len(v), pre2016=round(v.pre2016.mean(), 3),
                     bag_consistent=round(ok.mean(), 3), bag_consistent_bag_ge2016=round(ok[rec].mean(), 3),
                     bag_consistent_bag_lt2016=round(ok[~rec].mean(), 3),
                     conf_high=round(v.confidence.eq('high').mean(), 3)))
print(pd.DataFrame(rows).to_string(index=False))
ms = list(L)
for i, m1 in enumerate(ms):
    for m2 in ms[i + 1:]:
        x, y = L[m1], L[m2]
        c = x.index.intersection(y.index)
        x, y = x.loc[c], y.loc[c]
        same_cls = (x.pre2016 == y.pre2016).mean()
        both = ~x.pre2016 & ~y.pre2016
        ex = (x.exact[both] == y.exact[both]).mean()
        ex1 = ((x.exact[both] - y.exact[both]).abs() <= 1).mean()
        old = x.exact.isna() & y.exact.isna()
        up = (x.upper[old] == y.upper[old]).mean()
        print(f'{m1} vs {m2}: n {len(c)}; same pre/post-2016 {same_cls:.3f}; both post-2016 n={both.sum()} exact {ex:.3f} '
              f'+-1 {ex1:.3f}; both "<=" n={old.sum()} same bound {up:.3f}')
