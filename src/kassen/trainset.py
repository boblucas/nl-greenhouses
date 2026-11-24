"""Training pairs from labelled windows: 8 cm RGB from the local 2026 tiles + greenhouse mask rasterised from
the window's RD polygons (labels are imagery-independent, so the WMS-made masks transfer to the tiles).

python -m kassen.trainset  -> data/train/windows/<window>.npz (rgb uint8 HxWx3, mask uint8 HxW, valid)
"""
import json
import math
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
import rasterio.features
from rasterio.transform import from_bounds
from rasterio.windows import from_bounds as win_from_bounds

from .windows import WIN
from .paths import WORK, TRAIN

TILES = (WORK / 'ortho2026')
OUT = TRAIN / 'windows'
GSD = 0.08


def read_window(bounds, tiles=None, gsd=None, pattern='2026_{x:06d}_{y:06d}_RGB_JPEG_hrl.tif'):
    """RGB from local 1 km tiles + validity mask (missing tiles stay invalid). Default: 8 cm mirror."""
    tiles, GSD = Path(tiles or TILES), gsd or globals()['GSD']
    minx, miny, maxx, maxy = bounds
    w, h = round((maxx - minx) / GSD), round((maxy - miny) / GSD)
    out, valid = np.zeros((h, w, 3), np.uint8), np.zeros((h, w), bool)
    for tx in range(int(math.floor(minx / 1000)) * 1000, int(math.ceil(maxx / 1000)) * 1000, 1000):
        for ty in range(int(math.floor(miny / 1000)) * 1000, int(math.ceil(maxy / 1000)) * 1000, 1000):
            p = tiles / pattern.format(x=tx, y=ty)
            if not p.exists():
                continue
            l, b, r, t = max(minx, tx), max(miny, ty), min(maxx, tx + 1000), min(maxy, ty + 1000)
            if l >= r or b >= t:
                continue
            c0, c1 = round((l - minx) / GSD), round((r - minx) / GSD)
            r0, r1 = round((maxy - t) / GSD), round((maxy - b) / GSD)
            with rasterio.open(p) as ds:
                win = win_from_bounds(l, b, r, t, ds.transform).round_offsets().round_lengths()
                a = ds.read((1, 2, 3), window=win, out_shape=(3, r1 - r0, c1 - c0))
            out[r0:r1, c0:c1] = np.moveaxis(a, 0, 2)
            valid[r0:r1, c0:c1] = True
    return out, valid


def export(name):
    meta = json.load(open(WIN / name / 'meta.json'))
    if 'final' not in meta:
        return None
    b = meta['bounds']
    rgb, valid = read_window(b)
    if not valid.any():
        return 'no tiles'
    h, w = valid.shape
    src = next((WIN / name / m for m in ('mask_refined.geojson', 'mask.geojson') if (WIN / name / m).exists()), None)
    g = gpd.read_file(src).geometry if src else []
    mask = rasterio.features.rasterize([x for x in g if not x.is_empty], (h, w), transform=from_bounds(*b, w, h),
                                       dtype='uint8') if len(g) else np.zeros((h, w), np.uint8)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f'{name}.npz', rgb=rgb, mask=mask, valid=valid, bounds=np.array(b))
    return f'{mask.mean():.3f} valid {valid.mean():.2f}'


if __name__ == '__main__':
    for d in sorted(WIN.iterdir()):
        if d.is_dir() and (d / 'meta.json').exists():
            print(d.name, export(d.name), flush=True)
