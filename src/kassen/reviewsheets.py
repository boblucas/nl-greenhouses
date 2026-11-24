"""Blind review sheets for arbitrary polygons (photo | outline | AHN height), 4 items per sheet.

render(items, out) with items a GeoDataFrame (RD) with columns item, m2, geometry. Same format as docs/SAMPLE_REVIEW.md.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
import requests
from PIL import Image, ImageDraw, ImageFont

from .trainset import read_window

S = 320
WCS = 'https://service.pdok.nl/rws/ahn/wcs/v1_0'


def ahn(b, cid):
    r = requests.get(WCS, timeout=120, params=[
        ('service', 'WCS'), ('version', '2.0.1'), ('request', 'GetCoverage'), ('coverageId', cid), ('format', 'image/tiff'),
        ('subset', f'x({b[0]:.1f},{b[2]:.1f})'), ('subset', f'y({b[1]:.1f},{b[3]:.1f})')])
    r.raise_for_status()
    with rasterio.MemoryFile(r.content) as m, m.open() as d:
        a = d.read(1).astype(np.float32)
        a[(a > 1e30) | (a < -1000)] = np.nan
        return a


def ndsm(b, fill=False):
    """Height above ground. fill=True: DTM is empty under buildings -> fill with the nearest ground value, so solid
    roofs get their real height instead of 0."""
    dtm = ahn(b, 'dtm_05m')
    if fill and np.isnan(dtm).any() and not np.isnan(dtm).all():
        from scipy.ndimage import distance_transform_edt
        dtm = dtm[tuple(distance_transform_edt(np.isnan(dtm), return_distances=False, return_indices=True))]
    return np.nan_to_num(ahn(b, 'dsm_05m') - dtm)


def crop_bounds(g):
    x0, y0, x1, y1 = g.bounds
    side = max(50.0, 1.4 * max(x1 - x0, y1 - y0))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2), side


def panel(r, font):
    g = r.geometry
    b, side = crop_bounds(g)
    rgb, _ = read_window(b, *([] if not hasattr(r, 'src16') or not r.src16 else []))
    im = Image.fromarray(rgb).resize((S, S), Image.Resampling.LANCZOS)
    try:
        h = ndsm(b)
    except Exception:
        h = np.zeros((10, 10), np.float32)
    hv = Image.fromarray((np.clip(h / 8, 0, 1) * 255).astype(np.uint8)).resize((S, S), Image.Resampling.NEAREST).convert('RGB')
    s = S / side
    out = Image.new('RGB', (3 * S + 8, S), 'black')
    out.paste(im, (0, 0))
    o, hh = im.copy(), hv.copy()
    for p in getattr(g, 'geoms', [g]):
        ln = [((x - b[0]) * s, (b[3] - y) * s) for x, y in p.exterior.coords]
        ImageDraw.Draw(o).line(ln, fill=(255, 255, 0), width=2)
        ImageDraw.Draw(hh).line(ln, fill=(255, 255, 0), width=1)
    out.paste(o, (S + 4, 0))
    out.paste(hh, (2 * S + 8, 0))
    ImageDraw.Draw(out).text((4, 2), f'item {r.item}  {r.m2:.0f} m2  ({side:.0f} m crop)', fill='yellow', font=font)
    return out


def render(items, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=16)
    rows = list(items.itertuples())
    with ThreadPoolExecutor(8) as pool:
        panels = list(pool.map(lambda r: panel(r, font), rows))
    for k in range(0, len(panels), 4):
        sheet = Image.new('RGB', (3 * S + 8, 4 * (S + 4)), 'black')
        for j, im in enumerate(panels[k:k + 4]):
            sheet.paste(im, (0, j * (S + 4)))
        sheet.save(out / f'sheet_{k // 4:03d}.jpg', quality=88)
    return (len(panels) + 3) // 4


# ---------------------------------------------------------------- v2: one object per sheet, 8 cm detail
P2 = 448


def _outline(im, g, b, width=2):
    s = im.size[0] / (b[2] - b[0])
    d = ImageDraw.Draw(im)
    for p in getattr(g, 'geoms', [g]):
        ln = [((x - b[0]) * s, (b[3] - y) * s) for x, y in p.exterior.coords]
        d.line(ln, fill=(0, 0, 0), width=width + 2)
        d.line(ln, fill=(255, 230, 0), width=width)
    return im


def sheet_v2(r, path, font, reader=read_window):
    """2x2: 2026 context | 2026 8 cm detail (36 m) / 2025 context | AHN height (0-8 m)."""
    from .imagery import fetch
    g = r.geometry
    b, side = crop_bounds(g)
    side = max(side, 60.0)
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    b = (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)
    rgb, _ = reader(b)
    ctx = Image.fromarray(rgb).resize((P2, P2), Image.Resampling.LANCZOS)
    p = g.representative_point()
    bd = (p.x - 17.92, p.y - 17.92, p.x + 17.92, p.y + 17.92)
    det = Image.fromarray(reader(bd)[0]).resize((P2, P2), Image.Resampling.NEAREST)
    try:
        old = fetch(b, 2025, P2).resize((P2, P2))
    except Exception:
        old = Image.new('RGB', (P2, P2), 'gray')
    try:
        h = ndsm(b)
    except Exception:
        h = np.zeros((10, 10), np.float32)
    hv = Image.fromarray((np.clip(h / 8, 0, 1) * 255).astype(np.uint8)).resize((P2, P2), Image.Resampling.NEAREST).convert('RGB')
    out = Image.new('RGB', (2 * P2 + 6, 2 * P2 + 84), 'black')
    for k, (im, bb, lab) in enumerate([(ctx, b, f'2026 context ({side:.0f} m)'), (det, bd, '2026 detail 8 cm (36 m)'),
                                       (old, b, '2025 same area'), (hv, b, 'AHN height above ground')]):
        _outline(im, g, bb, 1 if k == 1 else 2)
        x0, y0 = (k % 2) * (P2 + 6), 54 + (k // 2) * (P2 + 30)
        out.paste(im, (x0, y0))
        ImageDraw.Draw(out).text((x0 + 4, y0 - 24), lab, fill='white', font=font)
    ImageDraw.Draw(out).text((4, 2), f'item {r.item}   {r.m2:.0f} m2', fill='yellow', font=font)
    out.save(path, quality=90)


def render_v2(items, out, workers=8, reader=read_window):
    """reader: trainset.read_window (local 8 cm mirror) or kassen.remote.hybrid_reader (national)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=18)
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda r: sheet_v2(r, out / f'item_{r.item:05d}.jpg', font, reader), items.itertuples()))
    return len(items)
