"""Stream the national 2026 orthophoto to 16 cm tiles: download 8 cm tile -> average to 16 cm JPEG GeoTIFF -> delete
the 8 cm file (kept only if it already existed locally). Resumable (skips tiles whose 16 cm file exists).

python tools/national_fetch.py [--workers 12] [--limit N]
Out: $KASSEN_WORK/ortho2026_16/2026_<x>_<y>_16cm.tif ; progress $KASSEN_WORK/ortho2026_16/progress.txt
"""
import argparse
import json
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import rasterio
from rasterio.enums import Resampling
from kassen.paths import WORK  # noqa: E402

SRC = (WORK / 'ortho2026')
OUT = (WORK / 'ortho2026_16')
TMP = (WORK / 'tmp8')


def convert(src, dst):
    with rasterio.open(src) as ds:
        h, w = ds.height // 2, ds.width // 2
        a = ds.read((1, 2, 3), out_shape=(3, h, w), resampling=Resampling.average)
        prof = dict(driver='GTiff', height=h, width=w, count=3, dtype='uint8', crs=ds.crs,
                    transform=ds.transform * ds.transform.scale(ds.width / w, ds.height / h),
                    compress='JPEG', jpeg_quality=92, photometric='YCBCR', tiled=True, blockxsize=512, blockysize=512)
    tmp = dst.with_suffix('.part.tif')
    with rasterio.open(tmp, 'w', **prof) as o:
        o.write(a)
    tmp.rename(dst)


def one(item):
    (x, y), url = item
    dst = OUT / f'2026_{x:06d}_{y:06d}_16cm.tif'
    if dst.exists():
        return 'skip'
    local = SRC / Path(url).name
    if local.exists():
        convert(local, dst)
        return 'local'
    f = TMP / Path(url).name
    for attempt in range(5):
        r = subprocess.run(['curl', '-sS', '-f', '-L', '--retry', '5', '-C', '-', '-o', str(f), url])
        if r.returncode == 0:
            break
        time.sleep(10 * (attempt + 1))
    else:
        return 'FAIL'
    convert(f, dst)
    f.unlink()
    return 'net'


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    idx = json.load(open(Path(__file__).resolve().parents[1] / 'data/sources/ortho_index_2026.json'))['features']
    items = sorted(((tuple(int(v) for v in re.search(r'2026_(\d+)_(\d+)_RGB', f['properties']['file']).groups()),
                     f['properties']['file']) for f in idx))
    if a.limit:
        items = items[:a.limit]
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as pool, open(OUT / 'progress.txt', 'a') as log:
        for i, (it, st) in enumerate(zip(items, pool.map(one, items))):
            if st != 'skip':
                log.write(f'{i + 1}/{len(items)} {it[0][0]}_{it[0][1]} {st} t={time.time() - t0:.0f}\n')
                log.flush()
    (OUT / 'DONE').write_text('ok')
