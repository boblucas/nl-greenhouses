"""Build-year time strips: one image per greenhouse object with the PDOK orthophoto of every year 2016-2026
(2016-2020 25 cm, 2021-2026 HR), same square crop around the object, its 2026 outline in yellow.

python tools/year_strips.py --round y1 --n-recent 100 --n-random 100 [--ahn]
-> data/audit/<round>/items.parquet (item, oid, area_m2, bag_bouwjaar_min) + item_NNNNN.jpg
--ahn: re-render an existing round with AHN height panels inserted in the timeline by flight date: AHN1, AHN2 and AHN3
(tools/ahn_epochs.py crops), AHN4 (PDOK WCS) and the newest AHN5/6 (kassen.ahn6); height = DSM of that epoch minus the
AHN4 ground model (gap-filled), grey 0 (black) - 8 m (white), gaps filled by a 2.5 m max filter, 2026 outline in yellow.
Sample: objects glass_in_use; n-recent with BAG year >= 2016 (a change is expected in the strip), n-random from all.
"""
import argparse
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import geopandas as gpd
import laspy
import numpy as np
import pandas as pd
import requests
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import grey_dilation

sys.path.insert(0, 'src')
from kassen.ahn6 import ndsm_newest  # noqa: E402
from kassen.imagery import fetch  # noqa: E402
from kassen.reviewsheets import ahn  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--round', default='y1')
ap.add_argument('--n-recent', type=int, default=100)
ap.add_argument('--n-random', type=int, default=100)
ap.add_argument('--ahn', action='store_true')
ap.add_argument('--all', action='store_true', help='select every glass-in-use object (minus --exclude-round oids)')
ap.add_argument('--exclude-round', default=None)
ap.add_argument('--limit', type=int, default=None, help='smoke test: first N selected objects')
ap.add_argument('--no-render', action='store_true', help='only write items.parquet')
a = ap.parse_args()
OUT = Path('data/audit') / a.round
OUT.mkdir(parents=True, exist_ok=True)
d = gpd.read_parquet('data/product/nl_glass_greenhouses_2026.parquet',
                     columns=['oid', 'glass_in_use', 'area_m2', 'bag_bouwjaar_min', 'geometry'])
if a.ahn:
    s = pd.read_parquet(OUT / 'items.parquet').merge(d[['oid', 'geometry']], on='oid')
    DATES = json.load(open(OUT / 'ahn' / 'dates.json'))['item']
    ix4 = json.load(open('data/sources/ahn4_index.json'))
    from shapely.geometry import Point, shape
    S4 = gpd.GeoDataFrame([{'laz': r['laz']} for r in ix4], geometry=[shape(r['geom']) for r in ix4], crs=4326).to_crs(28992)
elif a.all:
    s = d[d.glass_in_use.eq(True)]
    if a.exclude_round:
        s = s[~s.oid.isin(pd.read_parquet(Path('data/audit') / a.exclude_round / 'items.parquet').oid)]
    s = s.sort_values('oid').head(a.limit).reset_index(drop=True)
    s['item'] = range(len(s))
else:
    d = d[d.glass_in_use.eq(True)]
    rec = d[d.bag_bouwjaar_min >= 2016].sample(a.n_recent, random_state=0)
    rnd = d.drop(rec.index).sample(a.n_random, random_state=0)
    s = pd.concat([rec, rnd]).sample(frac=1, random_state=1).reset_index(drop=True)
    s['item'] = range(len(s))
YEARS, S = range(2016, 2027), 300


def laz_date(url):
    try:
        b = requests.get(url, headers={'Range': 'bytes=0-4000'}, timeout=60).content
        return str(laspy.LasHeader.read_from(io.BytesIO(b)).creation_date)
    except Exception:  # noqa: BLE001
        return None


def hpanel(h, b, w, geoms, fill=5):
    # glass roofs give sparse laser returns (gaps / ground hits through the glass): max over 2.5 m makes the roof a block
    h = grey_dilation(np.where(np.isnan(h), -99, h), size=(fill, fill))
    im = Image.fromarray((np.clip(h / 8, 0, 1) * 255).astype(np.uint8)).resize((S, S), Image.NEAREST).convert('RGB')
    dr = ImageDraw.Draw(im)
    for g in geoms:
        dr.line([((px - b[0]) / (2 * w) * S, (b[3] - py) / (2 * w) * S) for px, py in g.exterior.coords], fill=(255, 230, 0), width=1)
    return im


def ahn_panels(r, b, w, geoms):
    """[(sort date, image, caption)] for AHN2, AHN3, AHN4, newest."""
    ground = ahn(b, 'dtm_05m')
    if np.isnan(ground).all():
        return []
    from scipy.ndimage import distance_transform_edt
    if np.isnan(ground).any():
        ground = ground[tuple(distance_transform_edt(np.isnan(ground), return_distances=False, return_indices=True))]
    out = []
    for ep in ('AHN1', 'AHN2', 'AHN3'):
        f = OUT / 'ahn' / f'{r.item}_{ep}.npy'
        dt = DATES.get(str(r.item), {}).get(ep) or []
        if ep == 'AHN1' and f.exists():
            dsm = np.load(f).astype(np.float32)
            hh, ww = min(dsm.shape[0], ground.shape[0]), min(dsm.shape[1], ground.shape[1])
            out.append(('1999-06-01', hpanel(dsm[:hh, :ww] - ground[:hh, :ww], b, w, geoms, fill=7),
                        'AHN1 height, flown 1996-2002 (sparse)'))
            continue
        if f.exists() and dt:
            dsm = np.load(f).astype(np.float32)
            hh, ww = min(dsm.shape[0], ground.shape[0]), min(dsm.shape[1], ground.shape[1])
            if abs(dsm.shape[0] - ground.shape[0]) <= 2:
                out.append((dt[0], hpanel(dsm[:hh, :ww] - ground[:hh, :ww], b, w, geoms), f'{ep} height, flown ~{dt[0][:7]}'))
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    hit = S4[S4.contains(Point(cx, cy))]
    d4 = laz_date(hit.laz.iloc[0]) if len(hit) else None
    out.append((d4 or '2021-01-01', hpanel(ahn(b, 'dsm_05m') - ground, b, w, geoms), f'AHN4 height, flown ~{(d4 or "2020-2022")[:7]}'))
    h, src = ndsm_newest(b)
    yr = src.split('_')[-1][:4] if src[-4:].isdigit() else '2025'
    out.append((f'{yr}-01-01' if src.startswith('AHN6') else f'{int(yr) - 1}-12-15', hpanel(h, b, w, geoms),
                f'{src} height (newest)'))
    return out


font = ImageFont.load_default(size=15)


def strip(r):
    x0, y0, x1, y1 = r.geometry.bounds
    cx, cy, w = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * 1.2 / 2 + 10
    b = (cx - w, cy - w, cx + w, cy + w)
    geoms = getattr(r.geometry, 'geoms', [r.geometry])
    panels = []
    for y in YEARS:
        im = fetch(b, y, S).resize((S, S))
        if y == 2026:
            dr = ImageDraw.Draw(im)
            for g in geoms:
                dr.line([((px - b[0]) / (2 * w) * S, (b[3] - py) / (2 * w) * S) for px, py in g.exterior.coords],
                        fill=(255, 230, 0), width=2)
        panels.append((f'{y}-04-01', im, f'photo {y}' + (' (outline = greenhouse 2026)' if y == 2026 else '')))
    if a.ahn:
        panels += ahn_panels(r, b, w, geoms)
    panels.sort(key=lambda p: p[0])
    nc = 6 if len(panels) <= 12 else (4 if len(panels) == 16 else 5)
    nr = -(-len(panels) // nc)
    out = Image.new('RGB', (nc * S, nr * (S + 22) + 24), 'black')
    ImageDraw.Draw(out).text((4, 3), f'item {r.item}   {2 * w:.0f} m wide   timeline left-to-right, top-to-bottom', fill='yellow', font=font)
    for k, (_, im, cap) in enumerate(panels):
        X, Y = (k % nc) * S, (k // nc) * (S + 22) + 24
        out.paste(im, (X, Y + 22))
        ImageDraw.Draw(out).text((X + 4, Y + 2), cap, fill='white' if cap.startswith('photo') else (120, 220, 255), font=font)
    out.save(OUT / f'item_{r.item:05d}.jpg', quality=88)


if not a.ahn:
    s.drop(columns='geometry').to_parquet(OUT / 'items.parquet')
if a.no_render:
    print(len(s), 'items ->', OUT)
    sys.exit()
done = {int(f.stem[5:]) for f in OUT.glob('item_*.jpg')} if a.ahn and a.all else set()   # resume


def safe(r):
    try:
        strip(r)
    except Exception as e:  # noqa: BLE001
        print('fail', r.item, str(e)[:120], flush=True)


with ThreadPoolExecutor(8) as pool:
    list(pool.map(safe, [r for r in s.itertuples() if r.item not in done]))
print(len(s), 'strips ->', OUT)
