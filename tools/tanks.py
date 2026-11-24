"""Heat buffer tanks near greenhouses: upright cylinders in the newest AHN height (AHN6 2025/2026, else AHN4; kassen.ahn6).

python tools/tanks.py [--workers 16] -> data/product/buffer_tanks.parquet (+ near_misses.parquet for validation)
Tiles: every 1 km tile within 150 m of a greenhouse object of the national product (glass_in_use or agent class glass /
plastic greenhouse). Each tile is read with a 30 m margin; a detection is kept by the tile that contains its centre.
Candidate = connected area > 5 m above ground, 8-50 m equivalent diameter, circularity > 0.8, flat top (sd of the eroded
interior < 0.8 m), not green in the 2026 photo. Accepted tank: median height 9-30 m (prototype on 9 km2 Westland: all 8
tanks kept, all 4 houses / sheds of 6-7 m dropped). Near misses (height 6-9 m or circularity 0.7-0.8) are kept apart.
Volume = pi * (d / 2)^2 * height (AHN; tanks built after the AHN flight are missing).
"""
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import ndimage
from kassen.paths import WORK  # noqa: E402

sys.path.insert(0, 'src')
from kassen.ahn6 import ndsm_newest  # noqa: E402
from kassen.trainset import read_window  # noqa: E402

W = int(sys.argv[sys.argv.index('--workers') + 1]) if '--workers' in sys.argv else 16
M = 30.0
prod = gpd.read_parquet('data/product/nl_glass_greenhouses_2026.parquet')
gh = prod[(prod.status == 'ok') & (prod.glass_in_use | prod.agent_class.isin(['glass_greenhouse', 'plastic_greenhouse']))]
near = gh.buffer(150).union_all()
xs = np.arange(int(near.bounds[0] // 1000) * 1000, near.bounds[2], 1000)
ys = np.arange(int(near.bounds[1] // 1000) * 1000, near.bounds[3], 1000)
from shapely.geometry import box  # noqa: E402
from shapely.prepared import prep  # noqa: E402
pn = prep(near)
tiles = [(int(x), int(y)) for x in xs for y in ys if pn.intersects(box(x, y, x + 1000, y + 1000))]
print(len(gh), 'greenhouse objects;', len(tiles), 'tiles to scan', flush=True)


def scan(t):
    x0, y0 = t
    b = (x0 - M, y0 - M, x0 + 1000 + M, y0 + 1000 + M)
    for _ in range(3):
        try:
            h, src = ndsm_newest(b)
            break
        except Exception:  # noqa: BLE001
            h = None
    if h is None:
        return [('FAIL', x0, y0)]
    rgb, _ = read_window(b, str(WORK / 'ortho2026_16'), 0.16, '2026_{x:06d}_{y:06d}_16cm.tif')
    lab, _ = ndimage.label(h > 5)
    out = []
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        m = lab[sl] == i
        a = m.sum() * 0.25
        if a < 50 or a > 1964:                       # 8-50 m equivalent diameter
            continue
        cnt, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        per = cv2.arcLength(cnt[0], True) * 0.5
        circ = 4 * np.pi * a / per ** 2 if per > 0 else 0
        if circ < 0.7:
            continue
        inner = ndimage.binary_erosion(m, iterations=2)
        hh = h[sl][inner] if inner.sum() > 10 else h[sl][m]
        sd, hm = float(hh.std()), float(np.median(hh))
        cy, cx = ndimage.center_of_mass(m)
        X, Y = b[0] + (sl[1].start + cx) * 0.5, b[3] - (sl[0].start + cy) * 0.5
        if not (x0 <= X < x0 + 1000 and y0 <= Y < y0 + 1000):
            continue                                  # centre belongs to a neighbouring tile
        d = 2 * np.sqrt(a / np.pi)
        px, py, r = int((X - b[0]) / 0.16), int((b[3] - Y) / 0.16), max(2, int(d / 0.16 / 2 * 0.7))
        patch = rgb[max(0, py - r):py + r, max(0, px - r):px + r].reshape(-1, 3).astype(float)
        green = float((patch[:, 1] - patch[:, [0, 2]].max(1)).mean()) if len(patch) else 0.0
        if sd >= 0.8 or green >= 5:
            continue
        kind = 'tank' if (circ >= 0.8 and 9 <= hm <= 30) else ('near_miss' if hm >= 6 else None)
        if kind:
            out.append((kind, X, Y, round(d, 1), round(hm, 1), round(circ, 3), round(sd, 2), round(green, 1), src))
    return out


with ThreadPoolExecutor(W) as pool:
    res = [r for rs in pool.map(scan, tiles) for r in rs]
fails = [r for r in res if r[0] == 'FAIL']
df = pd.DataFrame([r for r in res if r[0] != 'FAIL'], columns=['kind', 'x', 'y', 'diameter_m', 'height_m', 'circularity', 'top_sd',
                                                               'green', 'ahn_source'])
g = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.x, df.y), crs=28992)
g['volume_m3'] = (np.pi * (g.diameter_m / 2) ** 2 * g.height_m).round(0)
j = gpd.sjoin_nearest(g, gh[['oid', 'geometry']], max_distance=150, distance_col='dist_greenhouse_m')
j = j[~j.index.duplicated()]
g['greenhouse_oid'], g['dist_greenhouse_m'] = j.oid.reindex(g.index).values, j.dist_greenhouse_m.reindex(g.index).round(1).values
gm = gpd.read_parquet('data/sources/gemeenten_2026.parquet').to_crs(28992)
k = gpd.sjoin(g[['geometry']], gm[['naam', 'geometry']], predicate='within')
g['gemeente'] = k[~k.index.duplicated()].naam.reindex(g.index).values
ll = g.geometry.to_crs(4326)
g['lon'], g['lat'] = ll.x.round(6), ll.y.round(6)
g = g[g.greenhouse_oid.notna() & g.gemeente.notna()].reset_index(drop=True)   # within 150 m of a greenhouse, in NL
g[g.kind == 'tank'].drop(columns='kind').to_parquet('data/product/buffer_tanks.parquet')
g[g.kind == 'near_miss'].drop(columns='kind').to_parquet('data/product/buffer_tank_near_misses.parquet')
t = g[g.kind == 'tank']
print(f'{len(fails)} tiles failed; tanks {len(t)} (volume {t.volume_m3.sum():,.0f} m3; diameter median {t.diameter_m.median():.1f} m, '
      f'height median {t.height_m.median():.1f} m); near misses {int((g.kind == "near_miss").sum())}')
