"""National object classification: crops for every merged detection >= MIN m2 (whole view + 8 cm detail via
kassen.remote.hybrid_reader), then the tree classifier ensemble (glass greenhouse in use, output 0).

python tools/objcls_nat.py data/product/nl_v4_detections.parquet runs/objcls_v7 [--min 1000] [--workers 16] [--chunk N]\n(exit 3 = more crops to do; loop it: while ...; [ $? -eq 3 ] || break; done)
-> $KASSEN_WORK/nat/crops/<oid>.npz (resumable), data/product/nl_v4_scores.parquet (oid, area_m2, p, p_seeds)
oid = row index in the detections parquet.
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from kassen.paths import WORK  # noqa: E402

sys.path.insert(0, 'src')
from kassen.objcls_model import crops, load_models, score  # noqa: E402
from kassen.remote import hybrid_reader, wms_reader  # noqa: E402

DET, RUN = sys.argv[1], sys.argv[2]
MIN = float(sys.argv[sys.argv.index('--min') + 1]) if '--min' in sys.argv else 1000.0
W = int(sys.argv[sys.argv.index('--workers') + 1]) if '--workers' in sys.argv else 16
WMS = '--wms' in sys.argv              # PDOK WMS 8 cm instead of the slow bucket (records src='wms' in the crop)
READER = wms_reader if WMS else hybrid_reader
C = (WORK / 'nat/crops')
C.mkdir(parents=True, exist_ok=True)
d = gpd.read_parquet(DET)
d = d[d.area_m2 >= MIN]
rp = d.representative_point()
order = np.lexsort(((rp.y // 1000).values, (rp.x // 1000).values))   # tile order: neighbours reuse cached remote files
print(len(d), 'objects >=', MIN, 'm2', flush=True)


def one(oid):
    f = C / f'{oid}.npz'
    if f.exists():
        return 'skip'
    for k in range(3):
        try:
            r = crops(d.geometry[oid], reader=READER)
            break
        except Exception as e:  # noqa: BLE001  (bucket hiccups)
            err = e
    else:
        return f'FAIL {err}'
    if r is None:
        np.savez_compressed(f, none=1)
        return 'nodata'
    np.savez_compressed(f, a=r[0], b=r[1], src='wms' if WMS else 'original')
    return 'ok'


CHUNK = int(sys.argv[sys.argv.index('--chunk') + 1]) if '--chunk' in sys.argv else 0
todo = [o for o in d.index[order] if not (C / f'{o}.npz').exists()]
batch = todo[:CHUNK] if CHUNK else todo
with ThreadPoolExecutor(W) as pool:
    res = pd.Series(list(pool.map(one, batch)), index=batch, dtype=object)
print('crops:', res.str.split(' ').str[0].value_counts().to_dict(), f'remaining {len(todo) - len(batch)}', flush=True)
if len(todo) > len(batch):     # memory grows in long crop runs (unexplained leak): exit, the wrapper restarts us
    sys.exit(3)
nets = load_models(RUN)
rows = []
for oid in d.index:
    z = np.load(C / f'{oid}.npz')
    if 'a' in z:
        rows.append((oid, (z['a'], z['b'])))
ps = np.stack([score([n], [r[1] for r in rows]) for n in nets], 1)
out = pd.DataFrame({'oid': [r[0] for r in rows], 'p': ps.mean(1), 'p_min': ps.min(1), 'p_max': ps.max(1)})
out['area_m2'] = d.area_m2.reindex(out.oid).values
out.to_parquet(Path(DET).with_name(Path(DET).stem.replace('detections', 'scores') + '.parquet'))
print(f'scored {len(out)}; p>=0.5: {(out.p >= 0.5).sum()}, band [0.25,0.95): {((out.p >= 0.25) & (out.p < 0.95)).sum()}')
