"""Merge the agent reviews of buffer-tank detections (audits tk1, tk2, tk3) into data/product/buffer_tanks.parquet.

python tools/tank_confirm.py
Adds per detection: agent_kind, agent_count, agent_confidence, engine_signs, agent_note, review (tk1/tk2/tk3), and
confirmed_buffer = agent_kind == 'buffer_tank' (reviewed detections) - the product links only confirmed buffers.
Matching by detection centre (x, y).
"""
import geopandas as gpd
import pandas as pd

t = gpd.read_parquet('data/product/buffer_tanks.parquet')
for c in ['agent_kind', 'agent_count', 'agent_confidence', 'engine_signs', 'agent_note', 'review']:
    if c in t:
        t = t.drop(columns=c)
lab = []
for r in ['tk3', 'tk2', 'tk1']:                     # later rounds first (keep='first' below)
    it = gpd.read_parquet(f'data/audit/{r}/items.parquet')
    v = pd.concat([pd.read_json(f, lines=True) for f in sorted(__import__('glob').glob(f'labels/audit/{r}_part*.jsonl'))])
    v = v.drop_duplicates('item', keep='last')
    x = it[['item', 'x', 'y']].merge(v, on='item')
    x['review'] = r
    lab.append(x)
lab = pd.concat(lab, ignore_index=True)
lab['key'] = list(zip(lab.x.round(2), lab.y.round(2)))
lab = lab.drop_duplicates('key', keep='first').set_index('key')
k = pd.Series(list(zip(t.x.round(2), t.y.round(2))), index=t.index)
get = lambda col: k.map(lab[col]) if col in lab else None  # noqa: E731
t['agent_kind'] = get('kind')
t['agent_count'] = get('count')
t['agent_confidence'] = get('confidence')
t['engine_signs'] = get('engine_signs')
t['agent_note'] = get('note')
t['review'] = get('review')
t['confirmed_buffer'] = t.agent_kind.eq('buffer_tank')
t.to_parquet('data/product/buffer_tanks.parquet')
rv = t[t.agent_kind.notna()]
print(f'{len(t)} detections, {len(rv)} reviewed; confirmed buffer tanks {int(t.confirmed_buffer.sum())} '
      f'(volume {t[t.confirmed_buffer].volume_m3.sum():,.0f} m3); likely_buffer & reviewed but not a buffer: '
      f'{int((t.likely_buffer & t.agent_kind.notna() & ~t.confirmed_buffer).sum())}; unreviewed likely: '
      f'{int((t.likely_buffer & t.agent_kind.isna()).sum())}')
print('kinds among reviewed:', rv.agent_kind.value_counts().to_dict())
