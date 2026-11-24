"""AHN height metrics per national object: newest AHN (AHN6 2025/2026 where available, else PDOK WCS = AHN4; kassen.ahn6).

python tools/heights.py [--workers 16] -> data/product/heights.parquet (oid, ahn_share_gt2m, ahn_h50_gt2m, ahn_h90, ahn_h99,
ahn_newer)
Height above ground = DSM - DTM with DTM gaps under buildings filled by the nearest ground value (reviewsheets.ndsm).
Glass lets part of the laser through, so cells inside a glasshouse mix ground, crop and roof-frame returns:
ahn_h99 ~ top of the roof (ridge); ahn_h50_gt2m ~ typical roof-structure height. No fixed gutter offset is applied.
ahn_newer: object present in the 2026 photo but < 5 % of its cells above 2 m -> probably built after the AHN flight.
"""
import sys
from concurrent.futures import ThreadPoolExecutor

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio.features
from rasterio.transform import from_bounds

sys.path.insert(0, 'src')
from kassen.ahn6 import ndsm_newest  # noqa: E402

W = int(sys.argv[sys.argv.index('--workers') + 1]) if '--workers' in sys.argv else 16
det = gpd.read_parquet('data/product/nl_v4_detections.parquet')
d = det[det.area_m2 >= 500]


def one(oid):
    g = d.geometry[oid]
    x0, y0, x1, y1 = g.bounds
    b = (x0 - 2, y0 - 2, x1 + 2, y1 + 2)
    for _ in range(3):
        try:
            h, src = ndsm_newest(b)
            break
        except Exception:  # noqa: BLE001
            h = None
    if h is None:
        return (oid, np.nan, np.nan, np.nan, np.nan, None)
    n, m = h.shape
    inside = rasterio.features.rasterize([g], (n, m), transform=from_bounds(*b, m, n)).astype(bool)
    v = h[inside]
    if v.size == 0:
        return (oid, np.nan, np.nan, np.nan, np.nan, src)
    up = v[v > 2]
    return (oid, float(np.mean(v > 2)), float(np.median(up)) if up.size else np.nan,
            float(np.percentile(v, 90)), float(np.percentile(v, 99)), src)


with ThreadPoolExecutor(W) as pool:
    rows = list(pool.map(one, d.index))
out = pd.DataFrame(rows, columns=['oid', 'ahn_share_gt2m', 'ahn_h50_gt2m', 'ahn_h90', 'ahn_h99', 'ahn_source']).round(2)
out['ahn_newer'] = out.ahn_share_gt2m < 0.05
out.to_parquet('data/product/heights.parquet')
print(out.ahn_source.value_counts().to_dict())
print(len(out), 'objects;', int(out.ahn_share_gt2m.isna().sum()), 'failed;', int(out.ahn_newer.sum()), 'newer than AHN;',
      'ahn_h99 quantiles', out.ahn_h99.quantile([.1, .5, .9]).round(1).to_dict())
