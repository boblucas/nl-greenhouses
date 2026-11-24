"""Window labelling toolkit: greenhouse masks that follow the photo, not BAG.

A window (default 160 m at 0.16 m/px) is cut into superpixels (SLIC). A proposal marks the superpixels that lie
mostly inside footprints already labelled greenhouse; an agent then corrects it by superpixel id on a rendered
sheet. The accepted mask is stored as RD polygons, so it can be re-rasterised onto any imagery grid.
"""
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio.features
import shapely
from PIL import Image, ImageDraw, ImageFont
from rasterio.transform import from_bounds
from scipy import ndimage
from skimage.segmentation import find_boundaries, slic

from .imagery import fetch

ROOT = Path(__file__).resolve().parents[2]
WIN = ROOT / 'data' / 'windows'


def bounds_of(cx, cy, side=160.0):
    return cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2


def superpixels(img, n=1200, compactness=10, max_px=2500, cell=40):
    """SLIC, then split any superpixel larger than max_px along a cell-px grid (huge ones straddle edges)."""
    seg = slic(np.asarray(img), n_segments=n, compactness=compactness, start_label=1, convert2lab=True)
    size = np.bincount(seg.ravel())
    big = size[seg] > max_px
    ys, xs = np.indices(seg.shape)
    key = np.where(big, seg * 10_000 + (ys // cell) * 100 + xs // cell, seg)
    _, seg = np.unique(key, return_inverse=True)
    return seg.reshape(key.shape) + 1


def proposal(seg, bounds, footprints, min_share=0.5):
    """Superpixel ids whose area is >= min_share inside the given footprints."""
    h, w = seg.shape
    t = from_bounds(*bounds, w, h)
    geoms = [g for g in footprints.intersection(shapely.box(*bounds)) if not g.is_empty]
    if not geoms:
        return set()
    inside = rasterio.features.rasterize(geoms, (h, w), transform=t).astype(bool)
    tot = np.bincount(seg.ravel())
    hit = np.bincount(seg.ravel(), weights=inside.ravel(), minlength=len(tot))
    return {int(i) for i in np.nonzero((tot > 0) & (hit >= min_share * np.maximum(tot, 1)))[0]}


def render(img, seg, sel, path, ids=True, title='', scale=1.0):
    """Selected superpixels tinted magenta, all superpixel borders drawn, ids at centroids."""
    a = np.asarray(img).astype(np.float32)
    m = np.isin(seg, list(sel))
    a[m] = 0.55 * a[m] + 0.45 * np.array([255, 0, 200])
    b = find_boundaries(seg, mode='inner')
    a[b] = 0.4 * a[b] + 0.6 * np.array([255, 255, 255]) if ids else a[b]
    edge = find_boundaries(m, mode='inner')
    a[edge] = [255, 230, 0]
    im = Image.fromarray(a.clip(0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    if ids:
        f = ImageFont.load_default(size=int(13 * scale))
        n = seg.max() + 1
        # label position: the pixel deepest inside each superpixel (always inside, even for odd shapes)
        dist = ndimage.distance_transform_edt(~find_boundaries(seg, mode='inner'))
        order = np.lexsort((dist.ravel(), seg.ravel()))
        last = np.r_[np.nonzero(np.diff(seg.ravel()[order]))[0], len(order) - 1]
        pos = order[last]
        cy, cx = np.zeros(n), np.zeros(n)
        cy[seg.ravel()[pos]], cx[seg.ravel()[pos]] = pos // seg.shape[1], pos % seg.shape[1]
        cnt = np.bincount(seg.ravel(), minlength=n)
        for i in range(1, n):
            if cnt[i]:
                s = str(i)
                hw, hh = 4 * scale * len(s), 8 * scale
                d.rectangle((cx[i] - hw - 1, cy[i] - hh, cx[i] + hw + 1, cy[i] + hh - 1), fill=(0, 0, 0))
                d.text((cx[i] - hw, cy[i] - hh), s, fill=(255, 255, 255), font=f)
    if title:
        d.text((6, 4), title, fill='yellow', font=ImageFont.load_default(size=20))
    im.save(path, quality=90)


def mask_polygons(seg, sel, bounds):
    h, w = seg.shape
    m = np.isin(seg, list(sel)).astype(np.uint8)
    t = from_bounds(*bounds, w, h)
    return [shapely.geometry.shape(g) for g, v in rasterio.features.shapes(m, mask=m.astype(bool), transform=t) if v]


def prepare(name, cx, cy, footprints, side=160.0, px=1000):
    """Writes data/windows/<name>/{plain.jpg, proposal.jpg, seg.npy, meta.json}."""
    out = WIN / name
    out.mkdir(parents=True, exist_ok=True)
    b = bounds_of(cx, cy, side)
    img = fetch(b, 2026, px)
    seg = superpixels(img)
    sel = proposal(seg, b, footprints)
    img.save(out / 'plain.jpg', quality=92)
    np.save(out / 'seg.npy', seg.astype(np.int32))
    json.dump(dict(name=name, bounds=b, px=px, n_superpixels=int(seg.max()), proposal=sorted(sel)),
              open(out / 'meta.json', 'w'))
    sheets(name, img, seg, sel, 'proposal')
    return out


def overview(img, seg, sel, path, title):
    """Mask tinted, no ids, 100 px coordinate grid labelled on the margins (for zoom boxes / polygons)."""
    render(img, seg, sel, path, ids=False, title=title)
    im = Image.open(path)
    d = ImageDraw.Draw(im)
    f = ImageFont.load_default(size=14)
    w, h = im.size
    for v in range(100, w, 100):
        d.line((v, 0, v, h), fill=(0, 255, 255), width=1)
        d.line((0, v, w, v), fill=(0, 255, 255), width=1)
        d.text((v + 2, h - 18), str(v), fill=(0, 255, 255), font=f)
        d.text((2, v + 2), str(v), fill=(0, 255, 255), font=f)
    im.save(path, quality=90)


def sheets(name, img, seg, sel, stem):
    """<stem>.jpg overview + <stem>_q{0..3}.jpg quadrant zooms (2x, ids) for the agent."""
    out = WIN / name
    overview(img, seg, sel, out / f'{stem}.jpg', f'{name} {stem}')
    w, h = img.size
    for q, (x0, y0) in enumerate([(0, 0), (w // 2, 0), (0, h // 2), (w // 2, h // 2)]):
        x1, y1 = x0 + w // 2, y0 + h // 2
        crop = img.crop((x0, y0, x1, y1)).resize((w, h), Image.Resampling.LANCZOS)
        render(crop, np.kron(seg[y0:y1, x0:x1], np.ones((2, 2), dtype=seg.dtype)), sel, out / f'{stem}_q{q}.jpg',
               title=f'{name} {stem} q{q}: x {x0}-{x1}, y {y0}-{y1}', scale=1.2)


def in_polygons(seg, polys, share=0.5):
    """Superpixel ids with >= share of their pixels inside any of the pixel-coordinate polygons [(x, y), ...]."""
    if not polys:
        return set()
    m = rasterio.features.rasterize([shapely.Polygon(p) for p in polys], seg.shape).astype(bool)
    tot = np.bincount(seg.ravel())
    hit = np.bincount(seg.ravel(), weights=m.ravel(), minlength=len(tot))
    return {int(i) for i in np.nonzero((tot > 0) & (hit >= share * np.maximum(tot, 1)))[0]}


def finalize(name, add=(), remove=(), add_poly=(), remove_poly=()):
    """Apply corrections to the proposal: ids and/or pixel polygons (snapped to superpixels, >= 50 % inside).
    Order: proposal + add_poly - remove_poly + add - remove. Writes final.jpg / final_q*.jpg and mask.geojson."""
    out = WIN / name
    meta = json.load(open(out / 'meta.json'))
    seg = np.load(out / 'seg.npy')
    sel = ((set(meta['proposal']) | in_polygons(seg, add_poly)) - in_polygons(seg, remove_poly) | set(add)) - set(remove)
    img = Image.open(out / 'plain.jpg').convert('RGB')
    sheets(name, img, seg, sel, 'final')
    polys = mask_polygons(seg, sel, meta['bounds'])
    gpd.GeoDataFrame(geometry=polys, crs=28992).to_file(out / 'mask.geojson', driver='GeoJSON')
    meta.update(final=sorted(sel), add=list(add), remove=list(remove), add_poly=list(add_poly), remove_poly=list(remove_poly))
    json.dump(meta, open(out / 'meta.json', 'w'))
    return sel


def zoom(name, x0, y0, x1, y1, factor=3, which='current'):
    """Zoomed crop (pixel box of the 1000 px window) with ids, of the proposal or the current final selection.
    Writes data/windows/<name>/zoom.jpg and returns its path."""
    out = WIN / name
    factor, x0, y0, x1, y1 = max(1, round(factor)), int(x0), int(y0), int(x1), int(y1)
    meta = json.load(open(out / 'meta.json'))
    seg = np.load(out / 'seg.npy')[y0:y1, x0:x1]
    sel = set(meta.get('final', meta['proposal'])) if which == 'current' else set(meta['proposal'])
    img = Image.open(out / 'plain.jpg').convert('RGB').crop((x0, y0, x1, y1))
    w, h = img.size
    img = img.resize((w * factor, h * factor), Image.Resampling.LANCZOS)
    seg = np.kron(seg, np.ones((factor, factor), dtype=seg.dtype))
    render(img, seg, sel, out / 'zoom.jpg', title=f'{name} zoom x{factor} [{x0},{y0},{x1},{y1}]', scale=1.3)
    return out / 'zoom.jpg'


def refine(name, band_px=6, iters=5):
    """GrabCut edge refinement of the agent mask, only within +-band_px (~1 m) of its edge.
    Writes mask_refined.geojson and refined.jpg; returns share of mask pixels changed."""
    import cv2
    out = WIN / name
    meta = json.load(open(out / 'meta.json'))
    seg = np.load(out / 'seg.npy')
    f = np.isin(seg, meta['final']).astype(np.uint8)
    img = np.asarray(Image.open(out / 'plain.jpg').convert('RGB'))
    r = f
    if f.any() and not f.all():
        k = np.ones((2 * band_px + 1, 2 * band_px + 1), np.uint8)
        gc = np.full(f.shape, cv2.GC_BGD, np.uint8)
        gc[cv2.dilate(f, k) > 0] = cv2.GC_PR_BGD
        gc[f > 0] = cv2.GC_PR_FGD
        gc[cv2.erode(f, k) > 0] = cv2.GC_FGD
        cv2.grabCut(img[:, :, ::-1].copy(), gc, None, np.zeros((1, 65)), np.zeros((1, 65)), iters, cv2.GC_INIT_WITH_MASK)
        r = np.isin(gc, [cv2.GC_FGD, cv2.GC_PR_FGD]).astype(np.uint8)
    h, w = r.shape
    t = from_bounds(*meta['bounds'], w, h)
    polys = [shapely.geometry.shape(g) for g, v in rasterio.features.shapes(r, mask=r.astype(bool), transform=t) if v]
    gpd.GeoDataFrame(geometry=polys, crs=28992).to_file(out / 'mask_refined.geojson', driver='GeoJSON')
    a = img.astype(np.float32)
    a[r > 0] = 0.6 * a[r > 0] + 0.4 * np.array([255, 0, 200])
    Image.fromarray(a.astype(np.uint8)).save(out / 'refined.jpg', quality=90)
    return float((r ^ f).sum() / max(f.sum(), 1))
