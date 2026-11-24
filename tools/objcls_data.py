"""Two-view object crops for the object classifier.

view A 'whole': object bbox + 25 % margin (>= 40 m), 448 px, any resolution; view B 'detail': 8 cm, 448 px (35.8 m)
around a point inside the object. Each view: RGB + object mask (4 channels).
train: reviewed objects (s1 v2 items + r2 v3c items) outside the s1 test-half tiles, single-review labels.
test : gold objects (data/audit/c1_consensus.parquet), gold labels.
-> data/train/objcls/{index.parquet, <id>.npz}
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import cv2
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio.features
from rasterio.transform import from_bounds
from kassen.paths import TRAIN  # noqa: E402

sys.path.insert(0, 'src')
from kassen.trainset import read_window  # noqa: E402

OUT = TRAIN / 'objcls'
OUT.mkdir(parents=True, exist_ok=True)
P = 448
sp = pd.read_csv('data/audit/s1/tile_split.csv')
test_tiles = {(x, y) for x, y in sp[sp.half == 'test'][['x', 'y']].values}


def in_test(g):
    rp = g.representative_point()
    return (int(rp.x // 1000 * 1000), int(rp.y // 1000 * 1000)) in test_tiles


s1 = gpd.read_parquet('data/audit/s1/decisions.parquet')[['decision', 'geometry']].assign(src='s1')
r2 = gpd.read_parquet('data/audit/r2/decisions.parquet')[['decision', 'geometry']].assign(src='r2')
tr = gpd.GeoDataFrame(pd.concat([s1, r2], ignore_index=True), crs=28992)
tr = tr[tr.decision.isin(['greenhouse', 'partial', 'not']) & ~tr.geometry.apply(in_test)].reset_index(drop=True)
tr['y'] = tr.decision.isin(['greenhouse', 'partial']).astype(int)
tr['id'] = [f'tr_{s}_{i}' for s, i in zip(tr.src, tr.index)]
tr['split'] = 'train'
gold = gpd.read_parquet('data/audit/c1_consensus.parquet')
gold = gold[gold.final.isin(['gh', 'not'])].reset_index(drop=True)
gold['y'] = (gold.final == 'gh').astype(int)
gold['id'] = [f'gold_{i}' for i in gold['item']]
gold['split'] = 'test'
d = gpd.GeoDataFrame(pd.concat([tr[['id', 'y', 'split', 'geometry']], gold[['id', 'y', 'split', 'item', 'geometry']]],
                               ignore_index=True), crs=28992)
d['m2'] = d.area


def view(g, b, px, gsd=None):
    rgb, valid = read_window(b)
    rgb = cv2.resize(rgb, (px, px), interpolation=cv2.INTER_AREA)
    m = rasterio.features.rasterize([g], (px, px), transform=from_bounds(*b, px, px)).astype(np.uint8)
    return rgb, m, float(valid.mean())


def one(r):
    f = OUT / f'{r.id}.npz'
    if f.exists():
        return True
    g = r.geometry
    x0, y0, x1, y1 = g.bounds
    s = max(40.0, 1.25 * max(x1 - x0, y1 - y0))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    a_rgb, a_m, va = view(g, (cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2), P)
    p = g.representative_point()
    b_rgb, b_m, vb = view(g, (p.x - 17.92, p.y - 17.92, p.x + 17.92, p.y + 17.92), P)
    if min(va, vb) < 0.3:
        return False
    np.savez_compressed(f, a=np.concatenate([a_rgb, a_m[..., None] * 255], -1), b=np.concatenate([b_rgb, b_m[..., None] * 255], -1))
    return True


with ThreadPoolExecutor(12) as pool:
    ok = list(pool.map(one, d.itertuples()))
d = d[ok]
d.drop(columns='geometry').to_parquet(OUT / 'index.parquet')
print(d.groupby(['split', 'y']).size().to_dict(), 'test >=1000:', d[(d.split == 'test') & (d.m2 >= 1000)].groupby('y').size().to_dict())
