"""Height above ground from the newest AHN: AHN6 (flown 2025 / 2026, 1 km tiles of 0.5 m DSM + DTM on the PDOK object
storage, index data/sources/ahn_newest_index.json from the AHN download WFS 'newest' layer); where a tile has no AHN6,
AHN5 (flown 2023 / 2024, 6.25 x 5 km map sheets, data/sources/ahn5_index.json); else the PDOK AHN WCS (AHN4, 2020-2022).

ndsm_newest(bounds) -> (height above ground float32 HxW at 0.5 m, source str e.g. 'AHN6_2026' / 'AHN4_wcs' / 'mixed')
DTM gaps under buildings are filled with the nearest ground value (as reviewsheets.ndsm(fill=True)).
"""
import json
import math
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import from_bounds as win_from_bounds
from scipy.ndimage import distance_transform_edt

from .reviewsheets import ahn

ROOT = Path(__file__).resolve().parents[2]
ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', CPL_VSIL_CURL_ALLOWED_EXTENSIONS='.TIF', VSI_CACHE='TRUE',
           GDAL_HTTP_MAX_RETRY=5, GDAL_HTTP_RETRY_DELAY=3, CPL_VSIL_CURL_CACHE_SIZE=1 << 28)


@lru_cache(1)
def index():
    out = {}
    for r in json.load(open(ROOT / 'data/sources/ahn_newest_index.json')):
        x, y = map(int, r['tile'].split('_'))
        m = re.search(r'_(20\d\d)_', r['dsm'] or '')
        out[(x, y)] = (r['dsm'], r['dtm'], f"AHN6_{m[1] if m else 'unknown'}")
    return out


def _mosaic(bounds, which):
    minx, miny, maxx, maxy = bounds
    w, h = round((maxx - minx) / 0.5), round((maxy - miny) / 0.5)
    out = np.full((h, w), np.nan, np.float32)
    srcs = set()
    with rasterio.Env(**ENV):
        for tx in range(int(math.floor(minx / 1000)) * 1000, int(math.ceil(maxx / 1000)) * 1000, 1000):
            for ty in range(int(math.floor(miny / 1000)) * 1000, int(math.ceil(maxy / 1000)) * 1000, 1000):
                t = index().get((tx, ty))
                if t is None or not t[which]:
                    srcs.add(None)
                    continue
                l, b, r, top = max(minx, tx), max(miny, ty), min(maxx, tx + 1000), min(maxy, ty + 1000)
                if l >= r or b >= top:
                    continue
                c0, c1 = round((l - minx) / 0.5), round((r - minx) / 0.5)
                r0, r1 = round((maxy - top) / 0.5), round((maxy - b) / 0.5)
                with rasterio.open('/vsicurl/' + t[which]) as ds:
                    a = ds.read(1, window=win_from_bounds(l, b, r, top, ds.transform).round_offsets().round_lengths(),
                                out_shape=(r1 - r0, c1 - c0), masked=True)
                out[r0:r1, c0:c1] = a.filled(np.nan)
                srcs.add(t[2])
    return out, srcs


@lru_cache(1)
def ahn5_sheets():
    import geopandas as gpd
    from shapely.geometry import shape
    rows = json.load(open(ROOT / 'data/sources/ahn5_index.json'))
    g = gpd.GeoDataFrame([{k: r[k] for k in ('tile', 'dsm', 'dtm')} for r in rows],
                         geometry=[shape(r['geom']) for r in rows], crs=4326).to_crs(28992)
    g['year'] = g.dsm.str.extract(r'/(20\d\d)_')[0]
    return g


def _ahn5(bounds, which):
    from shapely.geometry import box
    s = ahn5_sheets()
    hit = s[s.intersects(box(*bounds))]
    if not len(hit):
        return None, None
    minx, miny, maxx, maxy = bounds
    w, h = round((maxx - minx) / 0.5), round((maxy - miny) / 0.5)
    out = np.full((h, w), np.nan, np.float32)
    with rasterio.Env(**ENV):
        for r in hit.itertuples():
            with rasterio.open('/vsicurl/' + getattr(r, which)) as ds:
                l, b, rr, t = max(minx, ds.bounds.left), max(miny, ds.bounds.bottom), min(maxx, ds.bounds.right), min(maxy, ds.bounds.top)
                if l >= rr or b >= t:
                    continue
                c0, c1 = round((l - minx) / 0.5), round((rr - minx) / 0.5)
                r0, r1 = round((maxy - t) / 0.5), round((maxy - b) / 0.5)
                a = ds.read(1, window=win_from_bounds(l, b, rr, t, ds.transform).round_offsets().round_lengths(),
                            out_shape=(r1 - r0, c1 - c0), masked=True)
                blk = out[r0:r1, c0:c1]
                blk[np.isnan(blk)] = a.filled(np.nan)[np.isnan(blk)]
    years = sorted(set(hit.year.dropna()))
    return out, 'AHN5_' + '+'.join(years)


def ndsm_newest(bounds):
    srcs = set()
    try:
        dsm, s1 = _mosaic(bounds, 0)
        dtm, s2 = _mosaic(bounds, 1)
        srcs = s1 | s2
    except Exception:  # noqa: BLE001
        srcs = {None}
    if None in srcs or not srcs:                       # any part without AHN6 -> AHN5 sheets, else WCS (AHN4)
        try:
            dsm, src = _ahn5(bounds, 'dsm')
            dtm, _ = _ahn5(bounds, 'dtm')
            if dsm is None or np.isnan(dsm).mean() > 0.2:
                raise ValueError('no AHN5')
        except Exception:  # noqa: BLE001
            dsm, dtm, src = ahn(bounds, 'dsm_05m'), ahn(bounds, 'dtm_05m'), 'AHN4_wcs'
    else:
        src = srcs.pop() if len(srcs) == 1 else 'mixed:' + '+'.join(sorted(srcs))
    if np.isnan(dtm).any() and not np.isnan(dtm).all():
        dtm = dtm[tuple(distance_transform_edt(np.isnan(dtm), return_distances=False, return_indices=True))]
    return np.nan_to_num(dsm - dtm), src
