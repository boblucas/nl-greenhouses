"""Imagery-variant test: build the gold test tiles as the national pipeline would see them.

python tools/variant_tiles.py  -> $KASSEN_WORK/variant/{avg16,wms}/2026_<x>_<y>_16cm.tif
avg16 = tools/national_fetch.convert of the local 8 cm (or 5 cm) tile; wms = tools/national_wms.tile.
Then: KASSEN_T16=$KASSEN_WORK/variant/wms python -m kassen.infer <ckpt> <out> --src16 --tiles test.csv
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from kassen.paths import WORK  # noqa: E402

sys.path.insert(0, 'tools')
from national_fetch import SRC, convert  # noqa: E402
from national_wms import tile, write  # noqa: E402

V = (WORK / 'variant')
sp = pd.read_csv('data/audit/s1/tile_split.csv')
xys = [tuple(v) for v in sp[sp.half == 'test'][['x', 'y']].values]


def one(xy):
    x, y = xy
    n = f'2026_{x:06d}_{y:06d}_16cm.tif'
    for d in ('avg16', 'wms'):
        (V / d).mkdir(parents=True, exist_ok=True)
    if not (V / 'avg16' / n).exists():
        convert(SRC / f'2026_{x:06d}_{y:06d}_RGB_JPEG_hrl.tif', V / 'avg16' / n)
    if not (V / 'wms' / n).exists():
        write(tile(x, y), x, y, V / 'wms' / n)


with ThreadPoolExecutor(6) as pool:
    list(pool.map(one, xys))
print(len(xys), 'test tiles')
