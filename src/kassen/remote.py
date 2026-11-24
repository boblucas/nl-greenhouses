"""Windowed reads of the original 2026 orthophoto (8 / 5 cm GeoTIFFs on the PDOK object storage) via HTTP range
requests, so classifier crops can be made nationally without keeping the 8 cm mosaic on disk.

read_window_remote(bounds, gsd=0.08) -> (rgb uint8 HxWx3, valid bool HxW), same contract as trainset.read_window.
hybrid_reader(bounds): windows wider than 72 m come from the local 16 cm national tiles (a 448 px view of them is
coarser than 16 cm anyway), smaller ones from the remote originals at 8 cm.
"""
import json
import math
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import from_bounds as win_from_bounds

from .trainset import read_window
from .paths import WORK

ROOT = Path(__file__).resolve().parents[2]
T16 = (WORK / 'ortho2026_16')
ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', CPL_VSIL_CURL_ALLOWED_EXTENSIONS='.tif', VSI_CACHE='TRUE',
           GDAL_HTTP_MAX_RETRY=5, GDAL_HTTP_RETRY_DELAY=3, GDAL_CACHEMAX=256,
           CPL_VSIL_CURL_CACHE_SIZE=1 << 30)   # 1 GB of cached remote regions (headers / tile index) shared by threads


@lru_cache(1)
def urls():
    idx = json.load(open(ROOT / 'data/sources/ortho_index_2026.json'))['features']
    return {tuple(int(v) for v in re.search(r'2026_(\d+)_(\d+)_RGB', f['properties']['file']).groups()): f['properties']['file']
            for f in idx}


def read_window_remote(bounds, gsd=0.08):
    minx, miny, maxx, maxy = bounds
    w, h = round((maxx - minx) / gsd), round((maxy - miny) / gsd)
    out, valid = np.zeros((h, w, 3), np.uint8), np.zeros((h, w), bool)
    u = urls()
    with rasterio.Env(**ENV):
        for tx in range(int(math.floor(minx / 1000)) * 1000, int(math.ceil(maxx / 1000)) * 1000, 1000):
            for ty in range(int(math.floor(miny / 1000)) * 1000, int(math.ceil(maxy / 1000)) * 1000, 1000):
                if (tx, ty) not in u:
                    continue
                l, b, r, t = max(minx, tx), max(miny, ty), min(maxx, tx + 1000), min(maxy, ty + 1000)
                if l >= r or b >= t:
                    continue
                c0, c1 = round((l - minx) / gsd), round((r - minx) / gsd)
                r0, r1 = round((maxy - t) / gsd), round((maxy - b) / gsd)
                with rasterio.open('/vsicurl/' + u[(tx, ty)]) as ds:
                    win = win_from_bounds(l, b, r, t, ds.transform).round_offsets().round_lengths()
                    a = ds.read((1, 2, 3), window=win, out_shape=(3, r1 - r0, c1 - c0))
                out[r0:r1, c0:c1] = np.moveaxis(a, 0, 2)
                valid[r0:r1, c0:c1] = True
    return out, valid


def hybrid_reader(bounds):
    if bounds[2] - bounds[0] > 72:
        return read_window(bounds, T16, 0.16, '2026_{x:06d}_{y:06d}_16cm.tif')
    return read_window_remote(bounds)


def wms_reader(bounds):
    """PDOK WMS 2026_orthoHR at 8 cm (fast; slightly softer than the originals, classifier p shifts up to ~0.16 on old
    glass); windows wider than 72 m from the local 16 cm tiles, like hybrid_reader."""
    from .imagery import fetch
    if bounds[2] - bounds[0] > 72:
        return read_window(bounds, T16, 0.16, '2026_{x:06d}_{y:06d}_16cm.tif')
    n = min(2048, max(64, round((bounds[2] - bounds[0]) / 0.08)))
    rgb = np.asarray(fetch(bounds, 2026, n).convert('RGB').resize((n, n)))
    return rgb, (rgb.max(2) > 0) | (rgb.min(2) < 255)
