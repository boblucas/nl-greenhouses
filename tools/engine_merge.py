"""Merge the engine-house audit en1 (docs/ENGINE.md, one agent vote per site) into data/product/buffer_tanks.parquet.

python tools/engine_merge.py
Adds per tank (all tanks of a site share the site's values): en_site, en_engine_house, en_n_stacks, en_plume,
en_cooler_banks, en_cooler_fans, en_gas_station, en_co2_tank, en_biomass, en_confidence, en_note.
Tank ids are 'T' + row number of buffer_tanks.parquet (as in tools/engine_sheets.py and tools/build_product.py).
"""
import glob

import geopandas as gpd
import pandas as pd

F = ['engine_house', 'n_stacks', 'plume', 'cooler_banks', 'cooler_fans', 'gas_station', 'co2_tank', 'biomass', 'confidence', 'note']
t = gpd.read_parquet('data/product/buffer_tanks.parquet').reset_index(drop=True)
t = t.drop(columns=[c for c in t if c.startswith('en_')])
it = pd.read_parquet('data/audit/en1/items.parquet', columns=['item', 'tank_ids'])
v = pd.concat([pd.read_json(f, lines=True) for f in sorted(glob.glob('labels/audit/en1_part*.jsonl'))])
v = v.drop_duplicates('item', keep='last')
s = it.merge(v, on='item')
s['tank_id'] = s.tank_ids.str.split()
s = s.explode('tank_id').set_index('tank_id')
tid = 'T' + t.index.astype(str)
t['en_site'] = tid.map(s['item']).values
for c in F:
    t['en_' + c] = tid.map(s[c]).values if c in s else None
t.to_parquet('data/product/buffer_tanks.parquet')
print(f'{len(v)} sites labelled of {len(it)}; tanks with en1 labels {t.en_site.notna().sum()} of {int(t.confirmed_buffer.sum())} confirmed')
print(v.engine_house.value_counts().to_dict(), 'stacks', int(v.n_stacks.sum()), 'plume', v.plume.value_counts().to_dict())
