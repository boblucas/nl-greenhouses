"""Fallback for tools/national_fetch.py when the object-storage bucket is slow: build the same 16 cm tile
(2026_<x>_<y>_16cm.tif, 6250x6250, same grid) from PDOK WMS 2026_orthoHR in 3x3 requests of 2084 px.

python tools/national_wms.py [--workers 8] [--reverse]          -> fills missing tiles in $KASSEN_WORK/ortho2026_16
python tools/national_wms.py --compare N                        -> WMS vs existing 8 cm-derived tiles (pixel stats)
Tiles built here are listed in $KASSEN_WORK/ortho2026_16/wms_tiles.txt (provenance).
"""
import argparse
import io
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
import requests
from PIL import Image
from rasterio.transform import from_origin
from kassen.paths import WORK  # noqa: E402

OUT = (WORK / 'ortho2026_16')
WMS = 'https://service.pdok.nl/hwh/luchtfotorgb/wms/v1_0'
N, S = 6250, 2084            # tile px at 16 cm; request px (3 x 2084 >= 6250)
_s = requests.Session()


def get(b):
    p = dict(service='WMS', version='1.3.0', request='GetMap', layers='2026_orthoHR', styles='', crs='EPSG:28992',
             bbox=','.join(f'{v:.2f}' for v in b), width=S, height=S, format='image/jpeg')
    for k in range(6):
        try:
            r = _s.get(WMS, params=p, timeout=120)
            if r.ok and r.headers.get('content-type', '').startswith('image'):
                return np.asarray(Image.open(io.BytesIO(r.content)).convert('RGB'))
        except requests.RequestException:
            pass
        time.sleep(5 * (k + 1))
    raise RuntimeError(f'WMS failed {b}')


def tile(x, y):
    """6250x6250x3 uint8, row 0 = north (y + 1000)."""
    a = np.zeros((3 * S, 3 * S, 3), np.uint8)
    m = S * 0.16
    for i in range(3):          # rows, north to south
        for j in range(3):
            a[i * S:(i + 1) * S, j * S:(j + 1) * S] = get((x + j * m, y + 1000 - (i + 1) * m, x + (j + 1) * m, y + 1000 - i * m))
    return a[:N, :N]


def write(a, x, y, dst):
    prof = dict(driver='GTiff', height=N, width=N, count=3, dtype='uint8', crs='EPSG:28992',
                transform=from_origin(x, y + 1000, 0.16, 0.16), compress='JPEG', jpeg_quality=92,
                photometric='YCBCR', tiled=True, blockxsize=512, blockysize=512)
    tmp = dst.with_suffix('.part.tif')
    with rasterio.open(tmp, 'w', **prof) as o:
        o.write(a.transpose(2, 0, 1))
    tmp.rename(dst)


def one(xy):
    x, y = xy
    dst = OUT / f'2026_{x:06d}_{y:06d}_16cm.tif'
    if dst.exists():
        return 'skip'
    try:
        write(tile(x, y), x, y, dst)
    except Exception as e:      # noqa: BLE001
        return f'FAIL {e}'
    return 'wms'


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--reverse', action='store_true')
    ap.add_argument('--compare', type=int, default=0)
    a = ap.parse_args()
    idx = json.load(open(Path(__file__).resolve().parents[1] / 'data/sources/ortho_index_2026.json'))['features']
    xys = sorted(tuple(int(v) for v in re.search(r'2026_(\d+)_(\d+)_RGB', f['properties']['file']).groups()) for f in idx)
    if a.compare:
        have = sorted(OUT.glob('2026_*_16cm.tif'))
        rng = np.random.default_rng(0)
        for p in [have[k] for k in rng.choice(len(have), a.compare, replace=False)]:
            x, y = map(int, re.search(r'2026_(\d+)_(\d+)_16cm', p.name).groups())
            with rasterio.open(p) as ds:
                ref = ds.read().transpose(1, 2, 0).astype(np.float32)
                assert ds.bounds.left == x and ds.bounds.top == y + 1000, ds.bounds
            w = tile(x, y).astype(np.float32)
            ok = (ref.sum(-1) > 0) & (ref.min(-1) < 254)
            d = np.abs(w - ref)[ok]
            gx = lambda v: np.abs(np.diff(v.mean(-1), axis=1))[ok[:, 1:]].mean()   # sharpness proxy
            # sub-pixel shift check: best integer shift within +-2 px on a central crop
            c = slice(2000, 4000)
            sh = min(((np.abs(np.roll(w[c, c], (dy, dx), (0, 1)) - ref[c, c]).mean(), dy, dx)
                      for dy in range(-2, 3) for dx in range(-2, 3)))
            print(f'{p.name}: MAD {d.mean():.2f} p95 {np.percentile(d, 95):.0f} meandiff {(w - ref)[ok].mean(0).round(2)} '
                  f'grad wms/ref {gx(w):.2f}/{gx(ref):.2f} best shift {sh[1:]} ({sh[0]:.2f})', flush=True)
        raise SystemExit
    if a.reverse:
        xys = xys[::-1]
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as pool, open(OUT / 'wms_tiles.txt', 'a') as log:
        for i, (xy, st) in enumerate(zip(xys, pool.map(one, xys))):
            if st != 'skip':
                log.write(f'{xy[0]}_{xy[1]} {st} t={time.time() - t0:.0f}\n')
                log.flush()
            if (OUT / 'DONE').exists() or (OUT / 'STOP_WMS').exists():
                break
