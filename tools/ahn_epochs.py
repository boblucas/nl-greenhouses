"""Old AHN epochs (AHN1 1996-2002, AHN2 ~2007-2012, AHN3 ~2014-2019) as height-above-ground crops around greenhouse objects.

python tools/ahn_epochs.py --round y1 [--workers 4]
-> data/audit/<round>/ahn/<item>_<epoch>.npy (float16 DSM at 0.5 m, square strip bounds as tools/year_strips.py)
   data/audit/<round>/ahn/dates.json ({epoch: {sheet: header creation date}})
The 0.5 m DSMs exist only as deflated GeoTIFFs inside zips (basisdata.nl/hwh-ahn, 170-300 MB per 6.25 x 5 km map sheet),
so every open streams the whole file: each needed sheet is downloaded once to $KASSEN_WORK/tmp_ahn, all object crops
of that sheet are cut, and the zip is deleted. AHN1 exists only as a point cloud (GeoTiles TU Delft, ground + object
points, ~40 MB per sheet, roughly 0.2-0.4 points/m2 on roofs): rasterised here as the max height per 0.5 m cell (NaN where
no point), no per-sheet date (flown 1996-2002 per the Nationaal Georegister). Ground for every epoch = the newest DTM (kassen.ahn6), height is
computed at render time. Date per sheet = LAZ header creation date (close to the flight: AHN5 '2023' sheet -> 2022-12).
"""
import argparse
import io
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import geopandas as gpd
import laspy
import numpy as np
import pandas as pd
import rasterio
import requests
from rasterio.windows import from_bounds
from shapely.geometry import box, shape
from kassen.paths import WORK  # noqa: E402

TMP = (WORK / 'tmp_ahn')
EPOCHS = {'AHN2': lambda t: (f'https://basisdata.nl/hwh-ahn/AHN2/DSM_50cm/r{t.lower()}.tif.zip', f'r{t.lower()}.tif',
                             f'https://basisdata.nl/hwh-ahn/AHN2/ahn2_laz_units_uitgefilterd/u{t.lower()}.laz'),
          'AHN3': lambda t: (f'https://basisdata.nl/hwh-ahn/AHN3/DSM_50cm/R_{t.upper()}.zip', f'R_{t.upper()}.TIF',
                             f'https://basisdata.nl/hwh-ahn/AHN3/LAZ/C_{t.upper()}.LAZ')}


def strip_bounds(g):
    x0, y0, x1, y1 = g.bounds
    cx, cy, w = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * 1.2 / 2 + 10
    return (cx - w, cy - w, cx + w, cy + w)


def header_date(url):
    try:
        b = requests.get(url, headers={'Range': 'bytes=0-4000'}, timeout=60).content
        return str(laspy.LasHeader.read_from(io.BytesIO(b)).creation_date)
    except Exception:  # noqa: BLE001
        return None


def ahn1(sheet, items, out):
    todo = [(i, b) for i, b in items if not (out / f'{i}_AHN1.part_{sheet}.npy').exists()]
    if not todo:
        return '1996/2002'
    for attempt in range(5):
        try:
            r = requests.get(f'https://geotiles.citg.tudelft.nl/AHN1/{sheet.upper()}.LAZ', timeout=600)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            L = laspy.read(io.BytesIO(r.content))
            break
        except Exception as e:  # noqa: BLE001
            print(f'{sheet} AHN1 attempt {attempt}: {str(e)[:120]}', flush=True)
            time.sleep(20 * (attempt + 1))
    else:
        return None
    x, y, z = np.asarray(L.x), np.asarray(L.y), np.asarray(L.z, np.float32)
    for i, b in todo:
        w, h = round((b[2] - b[0]) / .5), round((b[3] - b[1]) / .5)
        m = (x >= b[0]) & (x < b[2]) & (y > b[1]) & (y <= b[3])
        a = np.full((h, w), -np.inf, np.float32)
        np.maximum.at(a, (np.clip(((b[3] - y[m]) / .5).astype(int), 0, h - 1),
                          np.clip(((x[m] - b[0]) / .5).astype(int), 0, w - 1)), z[m])
        np.save(out / f'{i}_AHN1.part_{sheet}.npy', np.where(np.isinf(a), np.nan, a).astype(np.float16))
    return '1996/2002'


def do_sheet(job):
    sheet, items, out = job
    res = {'AHN1': ahn1(sheet, items, out)}
    for ep, f in EPOCHS.items():
        url, entry, laz = f(sheet)
        todo = [(i, b) for i, b in items if not (out / f'{i}_{ep}.part_{sheet}.npy').exists()]
        res[ep] = header_date(laz)
        if not todo:
            continue
        z = TMP / url.split('/')[-1]
        for attempt in range(5):
            try:
                with requests.get(url, stream=True, timeout=300) as r:
                    if r.status_code == 404:
                        break
                    r.raise_for_status()
                    with open(z, 'wb') as fh:
                        for c in r.iter_content(1 << 22):
                            fh.write(c)
                with rasterio.open(f'/vsizip/{z}/{entry}') as ds:
                    for i, b in todo:
                        w, h = round((b[2] - b[0]) / .5), round((b[3] - b[1]) / .5)
                        a = ds.read(1, window=from_bounds(*b, ds.transform), out_shape=(h, w), boundless=True,
                                    masked=True, fill_value=ds.nodata)
                        np.save(out / f'{i}_{ep}.part_{sheet}.npy', a.filled(np.nan).astype(np.float16))
                break
            except Exception as e:  # noqa: BLE001  (connection resets on the bucket: retry)
                print(f'{sheet} {ep} attempt {attempt}: {str(e)[:120]}', flush=True)
                time.sleep(20 * (attempt + 1))
            finally:
                z.unlink(missing_ok=True)
    return sheet, res


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--round', default='y1')
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    out = Path('data/audit') / a.round / 'ahn'
    out.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    it = pd.read_parquet(Path('data/audit') / a.round / 'items.parquet')
    g = gpd.read_parquet('data/product/nl_glass_greenhouses_2026.parquet', columns=['oid', 'geometry'])
    it = it.merge(g, on='oid')
    it['b'] = [strip_bounds(x) for x in it.geometry]
    ix = json.load(open('data/sources/ahn2_index.json'))
    sh = gpd.GeoDataFrame([{'tile': r['tile']} for r in ix], geometry=[shape(r['geom']) for r in ix], crs=4326).to_crs(28992)
    bx = gpd.GeoDataFrame(it[['item', 'b']], geometry=[box(*b) for b in it.b], crs=28992)
    j = gpd.sjoin(bx, sh, predicate='intersects')
    jobs = [(t, list(zip(grp['item'], grp.b)), out) for t, grp in j.groupby('tile')]
    print(len(it), 'items on', len(jobs), 'sheets', flush=True)
    dates = {}
    with ProcessPoolExecutor(a.workers) as pool:
        for n, (sheet, res) in enumerate(pool.map(do_sheet, jobs), 1):
            for ep, d in res.items():
                dates.setdefault(ep, {})[sheet] = d
            print(f'{n}/{len(jobs)} {sheet} {res}', flush=True)
    # mosaic sheet parts per item and epoch (objects on sheet borders)
    for i in it['item']:
        for ep in ['AHN1', *EPOCHS]:
            parts = sorted(out.glob(f'{i}_{ep}.part_*.npy'))
            if not parts:
                continue
            m = np.load(parts[0]).astype(np.float32)
            for p in parts[1:]:
                q = np.load(p).astype(np.float32)
                m = np.where(np.isnan(m), q, m)
            np.save(out / f'{i}_{ep}.npy', m.astype(np.float16))
            sheets = [p.name.split('part_')[1][:-4] for p in parts]
            dates.setdefault('item', {}).setdefault(str(i), {})[ep] = sorted({dates[ep].get(s) for s in sheets if dates[ep].get(s)})
    json.dump(dates, open(out / 'dates.json', 'w'), indent=1)
    print('done')
