"""Shape tests for buffer-tank detections on the newest AHN (kassen.ahn6): a tank is a 'table' (vertical wall, flat or
slightly conical roof); a tree is a dome, a house has a ridge.

python tools/tank_shape.py -> data/product/tank_shape.parquet (one row per detection in buffer_tanks + audited near misses)
Features (R = detected radius, h0 = median roof height):
  rim_ratio    median height in the ring 0.75-0.95 R / h0      (tank ~1, dome < 1)
  outside_h    median height in the ring 1.15-1.5 R             (tank: ground, ~0; dome / house: skirt or annexes)
  radial_slope slope of height vs r/R inside 0.9 R, in m        (dome strongly negative, tank ~0 or slightly negative)
  curv_max, curv_min  eigenvalues of the Hessian of a quadratic surface fitted to the roof (m per R^2):
               tank both ~0; dome both negative; ridge roof one strongly negative, one ~0 -> anisotropy
  anisotropy   |curv_min - curv_max| / (|curv_min| + |curv_max| + 0.5)
"""
import sys
from concurrent.futures import ThreadPoolExecutor

import geopandas as gpd
import numpy as np
import pandas as pd

sys.path.insert(0, 'src')
from kassen.ahn6 import ndsm_newest  # noqa: E402

t = gpd.read_parquet('data/product/buffer_tanks.parquet').reset_index(drop=True).assign(src='tank')
t['tid'] = 'T' + t.index.astype(str)
it = gpd.read_parquet('data/audit/tk1/items.parquet')
nm = it[it.src == 'near_miss'].copy()
nm['tid'] = 'N' + nm['item'].astype(str)
nm['geometry'] = nm.geometry.centroid
rows = pd.concat([t[['tid', 'x', 'y', 'diameter_m', 'height_m']], nm[['tid', 'x', 'y', 'diameter_m', 'height_m']]], ignore_index=True)


def feats(r):
    R = r.diameter_m / 2
    s = R * 1.6 + 2
    b = (r.x - s, r.y - s, r.x + s, r.y + s)
    try:
        h, src = ndsm_newest(b)
    except Exception:  # noqa: BLE001
        return None
    n = h.shape[0]
    yy, xx = np.mgrid[:n, :n]
    X = b[0] + (xx + 0.5) * 0.5 - r.x
    Y = b[3] - (yy + 0.5) * 0.5 - r.y
    rr = np.hypot(X, Y) / R
    top = rr < 0.9
    h0 = np.median(h[top])
    if h0 <= 0:
        return None
    rim = np.median(h[(rr > 0.75) & (rr < 0.95)])
    out = np.median(h[(rr > 1.15) & (rr < 1.5)])
    slope = np.polyfit(rr[top], h[top], 1)[0]
    u, v, z = X[top] / R, Y[top] / R, h[top]
    A = np.c_[u * u, v * v, u * v, u, v, np.ones_like(u)]
    c = np.linalg.lstsq(A, z, rcond=None)[0]
    ev = np.linalg.eigvalsh(np.array([[2 * c[0], c[2]], [c[2], 2 * c[1]]]))
    return dict(tid=r.tid, rim_ratio=rim / h0, outside_h=out, radial_slope=slope, curv_min=ev[0], curv_max=ev[1],
                anisotropy=abs(ev[0] - ev[1]) / (abs(ev[0]) + abs(ev[1]) + 0.5), ahn_source_shape=src)


with ThreadPoolExecutor(12) as pool:
    res = [f for f in pool.map(feats, rows.itertuples()) if f]
out = pd.DataFrame(res).round(3)
out.to_parquet('data/product/tank_shape.parquet')
print(len(out), 'of', len(rows), 'detections measured')
