"""PDOK orthophoto crops (WMS), cached on disk."""
import hashlib
import io
from pathlib import Path

import requests
from PIL import Image
from .paths import WORK

CACHE = (WORK / 'wms_cache')
WMS = 'https://service.pdok.nl/hwh/luchtfotorgb/wms/v1_0'
LAYERS = {**{y: f'{y}_ortho25' for y in range(2016, 2021)}, **{y: f'{y}_orthoHR' for y in range(2021, 2027)}}
_session = requests.Session()


def fetch(bounds, year=2026, px=768):
    """North-up RGB crop of RD bounds (minx, miny, maxx, maxy), px wide (height keeps the aspect)."""
    minx, miny, maxx, maxy = (round(v, 1) for v in bounds)
    w = px
    h = max(1, round(px * (maxy - miny) / (maxx - minx)))
    key = hashlib.sha256(f'{LAYERS[year]}:{minx}:{miny}:{maxx}:{maxy}:{w}:{h}'.encode()).hexdigest()[:24]
    path = CACHE / LAYERS[year] / key[:2] / f'{key}.jpg'
    if path.exists():
        return Image.open(path).convert('RGB')
    params = dict(service='WMS', version='1.3.0', request='GetMap', layers=LAYERS[year], styles='',
                  crs='EPSG:28992', bbox=f'{minx},{miny},{maxx},{maxy}', width=w, height=h, format='image/jpeg')
    for attempt in range(4):
        try:
            r = _session.get(WMS, params=params, timeout=90)
            r.raise_for_status()
            image = Image.open(io.BytesIO(r.content)).convert('RGB')
            break
        except Exception:
            if attempt == 3:
                raise
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, quality=90)
    return image
