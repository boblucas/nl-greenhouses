"""Engine / boiler house sheets around confirmed buffer-tank sites, with automatic exhaust-stack candidates from AHN.

python tools/engine_sheets.py [--test N] -> data/audit/en1/items.parquet (site, tank ids, x, y, view_m) + item_NNNNN.jpg
Sites: confirmed buffer tanks (data/product/buffer_tanks.parquet confirmed_buffer, else likely_buffer) clustered within 60 m.
Exhaust stacks are not detectable in AHN at 0.5 m (thin pipes 3-5 m above a roof give few returns) - the photo decides.
Panels: A 2026, 100-200 m (all tanks of the site + 20 m) with tanks yellow; B 2025 same area; C AHN height 0-25 m;
D 2026 8 cm, 40 m around the building (>= 50 m2) nearest to the tanks that is neither tank nor detected greenhouse (engine / boiler house).
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import geopandas as gpd
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from rasterio import features
from rasterio.transform import from_bounds
from scipy import ndimage
from shapely.geometry import box

sys.path.insert(0, 'src')
from kassen.ahn6 import ndsm_newest  # noqa: E402
from kassen.imagery import fetch  # noqa: E402

OUT = Path('data/audit/en1')
OUT.mkdir(parents=True, exist_ok=True)
P = 700
t = gpd.read_parquet('data/product/buffer_tanks.parquet').reset_index(drop=True)
t['tank_id'] = 'T' + t.index.astype(str)                 # same ids as build_product
t = t[t.confirmed_buffer] if 'confirmed_buffer' in t else t[t.likely_buffer]
t = t.reset_index(drop=True)
gh = gpd.read_parquet('data/product/nl_v4_detections.parquet', columns=['geometry'])
gh = gh[gh.intersects(t.buffer(130).union_all())]
cl = gpd.GeoDataFrame(geometry=t.buffer(30), crs=28992).dissolve().explode(index_parts=False).reset_index(drop=True)
t['site'] = gpd.sjoin(t[['geometry']], cl, predicate='within').index_right.reindex(t.index).values
sites = t.groupby('site').agg(x=('x', 'mean'), y=('y', 'mean'), n_tanks=('x', 'size'), tank_ids=('tank_id', ' '.join))
if '--test' in sys.argv:
    sites = sites.head(int(sys.argv[sys.argv.index('--test') + 1]))
font = ImageFont.load_default(size=16)


def sheet(item, s):
    cx, cy = s.x, s.y
    tk = t[t.site == s.Index]
    W = float(np.clip(2 * max(np.hypot(r.x - cx, r.y - cy) + r.diameter_m / 2 for r in tk.itertuples()) + 40, 100, 200))
    b = (cx - W / 2, cy - W / 2, cx + W / 2, cy + W / 2)
    bb = (cx - 70, cy - 70, cx + 70, cy + 70)
    h, src = ndsm_newest(bb)
    n = h.shape[0]
    yy, xx = np.mgrid[:n, :n]
    X, Y = bb[0] + (xx + .5) * .5, bb[3] - (yy + .5) * .5
    tank_mask = np.zeros_like(h, bool)
    for r in tk.itertuples():
        tank_mask |= np.hypot(X - r.x, Y - r.y) < r.diameter_m / 2 + 2
    # nearest building (>= 50 m2, > 3 m, not tank, not detected greenhouse) to the tanks -> detail panel centre
    g = gh[gh.intersects(box(*bb))]
    in_gh = features.rasterize(g.geometry, (n, n), transform=from_bounds(*bb, n, n)).astype(bool) if len(g) else np.zeros_like(tank_mask)
    blab, nb = ndimage.label((np.hypot(X - cx, Y - cy) < 60) & ~tank_mask & ~in_gh & (h > 3) & (h < 30))
    dx, dy = cx, cy
    if nb:
        area = ndimage.sum(np.ones_like(h), blab, range(1, nb + 1)) * 0.25
        com = ndimage.center_of_mass(np.ones_like(h), blab, range(1, nb + 1))
        best = None
        for a, (iy, ix) in zip(area, com):
            if a < 50:
                continue
            bx, by = bb[0] + (ix + .5) * .5, bb[3] - (iy + .5) * .5
            dist = min(np.hypot(bx - r.x, by - r.y) - r.diameter_m / 2 for r in tk.itertuples())
            if best is None or dist < best[0]:
                best = (dist, bx, by)
        if best:
            dx, dy = best[1], best[2]
    rgb = fetch(b, 2026, P).convert('RGB').resize((P, P))
    det = fetch((dx - 20, dy - 20, dx + 20, dy + 20), 2026, P).convert('RGB').resize((P, P))
    old = fetch(b, 2025, P).convert('RGB').resize((P, P))
    hb = ndsm_newest(b)[0] if W > 140 else h[round((70 - W / 2) * 2):round((70 + W / 2) * 2), round((70 - W / 2) * 2):round((70 + W / 2) * 2)]
    hv = Image.fromarray((np.clip(hb / 25, 0, 1) * 255).astype(np.uint8)).resize((P, P), Image.NEAREST).convert('RGB')
    for im in (rgb, hv):
        d = ImageDraw.Draw(im)
        for r in tk.itertuples():
            px, py, rr = (r.x - b[0]) / W * P, (b[3] - r.y) / W * P, r.diameter_m / 2 / W * P
            d.ellipse((px - rr, py - rr, px + rr, py + rr), outline=(255, 230, 0), width=3)
    ImageDraw.Draw(rgb).rectangle(((dx - 20 - b[0]) / W * P, (b[3] - dy - 20) / W * P,
                                   (dx + 20 - b[0]) / W * P, (b[3] - dy + 20) / W * P), outline=(0, 255, 255), width=2)
    out = Image.new('RGB', (2 * P + 6, 2 * P + 84), 'black')
    for k_, (im, lab_) in enumerate([(rgb, f'2026, {W:.0f} m (buffer tanks yellow, cyan = detail)'),
                                     (det, '2026 detail 8 cm, 40 m (cyan box)'), (old, f'2025, same {W:.0f} m'),
                                     (hv, f'height above ground 0-25 m ({src})')]):
        x0, y0 = (k_ % 2) * (P + 6), 54 + (k_ // 2) * (P + 30)
        out.paste(im, (x0, y0))
        ImageDraw.Draw(out).text((x0 + 4, y0 - 24), lab_, fill='white', font=font)
    ImageDraw.Draw(out).text((4, 2), f'item {item}   {len(tk)} buffer tank(s)', fill='yellow', font=font)
    out.save(OUT / f'item_{item:05d}.jpg', quality=90)
    return W, src


sites = sites.reset_index()
sites['item'] = np.arange(len(sites))
with ThreadPoolExecutor(12) as pool:
    res = list(pool.map(lambda a: sheet(*a), [(i, s) for i, s in zip(sites.item, sites.set_index('site').itertuples())]))
sites['view_m'] = [r[0] for r in res]
sites['ahn_source'] = [r[1] for r in res]
gpd.GeoDataFrame(sites, geometry=gpd.points_from_xy(sites.x, sites.y), crs=28992).to_parquet(OUT / 'items.parquet')
print(len(sites), 'sites; view size m:', sites.view_m.describe().round(0).to_dict())
