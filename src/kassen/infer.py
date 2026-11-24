"""Province-wide greenhouse prediction: per 1 km tile (+32 m margin) at 16 cm, resumable.

python -m kassen.infer runs/v1/best.pt runs/v1/gelderland [--limit N]
Per tile: <x>_<y>.png (probability, uint8, 16 cm, tile extent only) and <x>_<y>.parquet (polygons >= 20 m2, RD).
"""
import argparse
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import rasterio.features
import shapely
import torch
from rasterio.transform import from_bounds

from .train import MEAN, STD, model
from .trainset import TILES, read_window
from .paths import WORK
from .store import load_state

RES, MARGIN, CHUNK, OVERLAP = 0.16, 32.0, 1536, 128
MIN_M2 = 20.0


T16 = Path(os.environ.get('KASSEN_T16', WORK / 'ortho2026_16'))   # env override: imagery-variant tests
SRC16 = False   # set by --src16: read native 16 cm tiles instead of the 8 cm mirror


def nodata(rgb, k=31):
    """No-data: >= 5 m blobs of (near) exact white; whitewashed roofs are textured and survive the opening."""
    m = (rgb.min(2) >= 254).astype(np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((k, k), np.uint8)) > 0


def tile_list():
    out = []
    for p in sorted((T16 if SRC16 else TILES).glob('2026_*_16cm.tif' if SRC16 else '2026_*_RGB_JPEG_hrl.tif')):
        m = re.search(r'2026_(\d+)_(\d+)_', p.name)
        out.append((int(m[1]), int(m[2])))
    return out


def load_tile(xy):
    x, y = xy
    b = (x - MARGIN, y - MARGIN, x + 1000 + MARGIN, y + 1000 + MARGIN)
    if SRC16:
        rgb, valid = read_window(b, T16, 0.16, '2026_{x:06d}_{y:06d}_16cm.tif')
    else:
        rgb, valid = read_window(b)
        h, w = valid.shape
        rgb = cv2.resize(rgb, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        valid = cv2.resize(valid.astype(np.uint8), (w // 2, h // 2), interpolation=cv2.INTER_NEAREST) > 0
    valid &= ~nodata(rgb)                         # large exact-white areas = no data (not whitewash)
    return xy, rgb, valid


@torch.no_grad()
def prob_map(net, rgb):
    H, W = rgb.shape[:2]
    out = np.zeros((H, W), np.float32)
    x = torch.from_numpy(((rgb.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1)).cuda()
    step = CHUNK - 2 * OVERLAP
    for y0 in range(0, H, step):
        for x0 in range(0, W, step):
            ya, xa = max(0, min(y0 - OVERLAP, H - CHUNK)), max(0, min(x0 - OVERLAP, W - CHUNK))
            c = x[:, ya:ya + CHUNK, xa:xa + CHUNK]
            ch, cw = c.shape[1:]
            c = torch.nn.functional.pad(c[None], (0, (-cw) % 32, 0, (-ch) % 32), mode='reflect')
            with torch.autocast('cuda', dtype=torch.bfloat16):
                p = torch.sigmoid(net(c).float())[0, 0, :ch, :cw].cpu().numpy()
            # keep the centre part (edges of a chunk have less context), except at the image border
            cy0 = 0 if ya == 0 else OVERLAP
            cx0 = 0 if xa == 0 else OVERLAP
            out[ya + cy0:ya + p.shape[0], xa + cx0:xa + p.shape[1]] = p[cy0:, cx0:]
    return out


def polygons(prob, valid, xy):
    m = int(MARGIN / RES)
    p = prob[m:-m, m:-m]
    v = valid[m:-m, m:-m]
    mask = ((p >= 0.5) & v).astype(np.uint8)
    t = from_bounds(xy[0], xy[1], xy[0] + 1000, xy[1] + 1000, *mask.shape[::-1])
    geoms = [shapely.geometry.shape(g) for g, val in rasterio.features.shapes(mask, mask=mask.astype(bool), transform=t) if val]
    geoms = [g.simplify(0.1) for g in geoms if g.area >= MIN_M2]
    pmean = []
    for g in geoms:
        r = rasterio.features.rasterize([g], mask.shape, transform=t).astype(bool)
        pmean.append(float(p[r].mean()) if r.any() else 0.0)
    return gpd.GeoDataFrame(dict(tile=[f'{xy[0]}_{xy[1]}'] * len(geoms), area_m2=[g.area for g in geoms],
                                 p_mean=pmean), geometry=geoms, crs=28992), (p * 255).astype(np.uint8)


def prefetch(pool, fn, items, depth):
    """pool.map with at most `depth` results in flight (map() would read every tile ahead into memory)."""
    from collections import deque
    it, q = iter(items), deque()
    for x in it:
        q.append(pool.submit(fn, x))
        if len(q) >= depth:
            yield q.popleft().result()
    while q:
        yield q.popleft().result()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpt')
    ap.add_argument('out')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--tiles', help='csv with x,y columns (default: every local tile)')
    ap.add_argument('--src16', action='store_true', help='read 16 cm national tiles (tools/national_fetch.py)')
    a = ap.parse_args()
    global SRC16
    SRC16 = a.src16
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tiles = tile_list()
    if a.tiles:
        import pandas as pd
        want = set(map(tuple, pd.read_csv(a.tiles)[['x', 'y']].values.tolist()))
        tiles = [t for t in tiles if t in want]
    todo = [t for t in tiles if not (out / f'{t[0]}_{t[1]}.parquet').exists()]
    if a.limit:
        todo = todo[:a.limit]
    net = model().cuda().eval()
    net.load_state_dict(load_state(a.ckpt, 'cuda'))
    t0 = time.time()
    with ThreadPoolExecutor(4) as pool, open(out / 'progress.txt', 'a') as log:
        for i, (xy, rgb, valid) in enumerate(prefetch(pool, load_tile, todo, 6)):
            prob = prob_map(net, rgb)
            g, png = polygons(prob, valid, xy)
            cv2.imwrite(str(out / f'{xy[0]}_{xy[1]}.png'), png)
            g.to_parquet(out / f'{xy[0]}_{xy[1]}.parquet')
            log.write(f'{i + 1}/{len(todo)} {xy[0]}_{xy[1]} n={len(g)} m2={g.area_m2.sum():.0f} t={time.time() - t0:.0f}\n')
            log.flush()
    (out / 'DONE').write_text('ok')


if __name__ == '__main__':
    main()
