"""Split mixed objects (status 'mixed' in the national product) into clean parts: superpixel sheets for an agent.

python tools/split_prepare.py -> data/audit/split1/<oid>/{plain.jpg, ids.jpg, seg.npz, info.json}, data/audit/split1/oids.txt
plain.jpg: 2026 photo around the object (16 cm tiles, resampled so the long side is <= 1400 px), yellow outline.
ids.jpg:   the same with superpixels inside the object (cyan borders) and their ids.
seg.npz:   seg (int32, 0 = outside object), bounds, gsd.  info.json: area, earlier vote notes (parts with shares / locations).
"""
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio.features
from PIL import Image, ImageDraw, ImageFont
from rasterio.transform import from_bounds
from scipy import ndimage
from skimage.segmentation import find_boundaries, slic
from kassen.paths import WORK  # noqa: E402

sys.path.insert(0, 'src')
from kassen.trainset import read_window  # noqa: E402

OUT = Path('data/audit/split1')
T16 = (WORK / 'ortho2026_16')
prod = gpd.read_parquet('data/product/nl_glass_greenhouses_2026.parquet')
mixed = prod[prod.status == 'mixed']
font = ImageFont.load_default(size=13)
oids = []
for r in mixed.itertuples():
    x0, y0, x1, y1 = r.geometry.bounds
    side = max(x1 - x0, y1 - y0) + 20
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    b = (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)
    gsd = max(0.16, side / 1400)
    rgb, _ = read_window(b, T16, gsd, '2026_{x:06d}_{y:06d}_16cm.tif')
    n = rgb.shape[0]
    inside = rasterio.features.rasterize([r.geometry], (n, n), transform=from_bounds(*b, n, n)).astype(bool)
    k = int(np.clip(inside.sum() / 3000, 25, 220))
    seg = slic(rgb, n_segments=k, compactness=12, start_label=1, mask=inside, convert2lab=True).astype(np.int32)
    seg[~inside] = 0
    _, seg = np.unique(seg, return_inverse=True)            # renumber 1..K inside, 0 outside
    seg = seg.reshape(inside.shape).astype(np.int32)
    d = OUT / str(r.oid)
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / 'seg.npz', seg=seg, bounds=np.array(b), gsd=gsd)
    edge = find_boundaries(inside, mode='outer')
    plain = rgb.copy()
    plain[edge] = (255, 230, 0)
    Image.fromarray(plain).save(d / 'plain.jpg', quality=90)
    ids = rgb.copy()
    ids[find_boundaries(seg, mode='inner') & inside] = (0, 230, 255)
    ids[edge] = (255, 230, 0)
    im = Image.fromarray(ids)
    dr = ImageDraw.Draw(im)
    for i, (py, px) in enumerate(ndimage.center_of_mass(np.ones_like(seg), seg, range(1, seg.max() + 1)), 1):
        dr.text((px - 6, py - 7), str(i), fill='black', font=font, stroke_width=2, stroke_fill='white')
    im.save(d / 'ids.jpg', quality=92)
    json.dump({'oid': int(r.oid), 'area_m2': round(r.area_m2), 'n_superpixels': int(seg.max()), 'gsd_m': round(gsd, 3),
               'province': r.province, 'gemeente': r.gemeente, 'earlier_votes': r.notes}, open(d / 'info.json', 'w'), indent=1)
    oids.append(int(r.oid))
(OUT / 'oids.txt').write_text(' '.join(map(str, oids)))
print(len(oids), 'mixed objects prepared')
