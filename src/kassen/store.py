"""Files under 100 MB (GitHub limit) without loss.

Large parquets are written as a directory of the same name (e.g. data/product/nl_v4_detections.parquet/part-000.parquet,
...): geopandas / pandas / pyarrow read such a directory as one table, so readers need no change. Rows are split by
cumulative geometry size, row order and index are kept, every part carries the same schema metadata.
Large model checkpoints are stored as a directory of state-dict shards (runs/v4/best.pt/part-00.pt, ...);
load_state() reads a single file or a shard directory and returns the same state dict.
"""
import json
import lzma
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

MAX_MB = 90


def write_parts(df, path, meta=None, max_mb=MAX_MB):
    """Write a (Geo)DataFrame to `path` as one file if small enough, else as a directory of parts < max_mb."""
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    df.to_parquet(tmp)                          # geopandas writes the 'geo' metadata
    t = pq.read_table(tmp)
    tmp.unlink()
    if meta:
        t = t.replace_schema_metadata({**(t.schema.metadata or {}), **meta})
    return write_table_parts(t, path, max_mb)


def write_table_parts(t, path, max_mb=MAX_MB):
    """Write an arrow table as one parquet file < max_mb, else as a directory of row slices < max_mb each.
    Slices are cut by the cumulative byte size of the rows (geometry WKB dominates), row order is kept."""
    path = Path(path)
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()
    pq.write_table(t, path)
    total = path.stat().st_size
    if total < max_mb * 1e6:
        return [path]
    path.unlink()
    n = t.num_rows
    w = np.zeros(n)
    for c in t.columns:                         # bytes per row: variable-width columns by length, fixed by width
        if pa.types.is_binary(c.type) or pa.types.is_string(c.type) or pa.types.is_large_binary(c.type):
            w += np.nan_to_num(pc.binary_length(c).to_numpy(zero_copy_only=False).astype(float))
        else:
            w += c.nbytes / max(n, 1)
    cw = np.cumsum(w) / w.sum() * total         # estimated file bytes up to each row
    target = max_mb * 1e6 * 0.9
    while True:
        cut = np.searchsorted(cw, np.arange(1, int(total // target) + 2) * target)
        bounds = [0, *sorted({int(c) for c in cut if 0 < c < n}), n]
        path.mkdir(parents=True)
        out = []
        for k, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
            f = path / f'part-{k:03d}.parquet'
            pq.write_table(t.slice(a, b - a), f)
            out.append(f)
        if max(f.stat().st_size for f in out) < max_mb * 1e6:
            return out
        shutil.rmtree(path)                     # rare: compression differs per slice; retry with a tighter target
        target *= 0.8


def save_state(sd, path, max_mb=MAX_MB):
    """Save a state dict as one file, or as shards in a directory if it would exceed max_mb."""
    path = Path(path)
    size = sum(v.numel() * v.element_size() for v in sd.values() if torch.is_tensor(v))
    if size < max_mb * 1e6:
        torch.save(sd, path)
        return
    path.mkdir(parents=True, exist_ok=True)
    part, cur, k = {}, 0, 0
    for name, v in sd.items():
        n = v.numel() * v.element_size() if torch.is_tensor(v) else 0
        if part and cur + n > max_mb * 1e6:
            torch.save(part, path / f'part-{k:02d}.pt')
            part, cur, k = {}, 0, k + 1
        part[name], cur = v, cur + n
    torch.save(part, path / f'part-{k:02d}.pt')


MAGIC = b'KASSENPT1'


def save_packed(sd, path, preset=6):
    """Lossless single-file state dict, smaller than torch.save: all float32 weights concatenated and split into their
    4 byte planes (the sign/exponent byte compresses ~3x, mantissa bytes barely), then xz. Classifier v7 seed:
    111.5 MB -> 93.9 MB. Read with load_state (bit-identical tensors)."""
    names = list(sd)
    f32 = [n for n in names if sd[n].dtype == torch.float32]
    rest = [n for n in names if sd[n].dtype != torch.float32]
    a = np.concatenate([sd[n].contiguous().view(-1).numpy().view(np.uint8) for n in f32]).reshape(-1, 4) if f32 \
        else np.zeros((0, 4), np.uint8)
    payload = a.T.copy().tobytes() + b''.join(sd[n].contiguous().view(-1).numpy().tobytes() for n in rest)
    head = json.dumps({'names': names, 'f32': f32, 'rest': rest,
                       'meta': {n: [str(sd[n].dtype).split('.')[1], list(sd[n].shape)] for n in names}}).encode()
    with open(path, 'wb') as fh:
        fh.write(MAGIC + len(head).to_bytes(8, 'little') + head + lzma.compress(payload, preset=preset))


def _load_packed(path, map_location):
    raw = Path(path).read_bytes()
    k = len(MAGIC) + 8
    n = int.from_bytes(raw[len(MAGIC):k], 'little')
    h = json.loads(raw[k:k + n])
    data = lzma.decompress(raw[k + n:])
    size = lambda m: int(np.prod(h['meta'][m][1], dtype=np.int64)) * torch.empty(0, dtype=getattr(torch, h['meta'][m][0])).element_size()  # noqa: E731
    nf = sum(size(m) for m in h['f32'])
    f32 = np.frombuffer(data[:nf], np.uint8).reshape(4, -1).T.copy().view(np.float32).ravel()
    sd, off, pos = {}, 0, nf
    for m in h['f32']:
        c = size(m) // 4
        sd[m] = torch.from_numpy(f32[off:off + c].copy()).view(h['meta'][m][1])
        off += c
    for m in h['rest']:
        dt = getattr(torch, h['meta'][m][0])
        sd[m] = torch.frombuffer(bytearray(data[pos:pos + size(m)]), dtype=dt).view(h['meta'][m][1]).clone()
        pos += size(m)
    return {m: sd[m].to(map_location) for m in h['names']}


def load_state(path, map_location='cpu'):
    """State dict from a checkpoint file, a packed file (save_packed) or a directory of shards (same keys, same order)."""
    path = Path(path)
    if path.is_file() and path.open('rb').read(len(MAGIC)) == MAGIC:
        return _load_packed(path, map_location)
    if path.is_dir():
        sd = {}
        for f in sorted(path.glob('part-*.pt')):
            sd.update(torch.load(f, map_location=map_location))
        return sd
    return torch.load(path, map_location=map_location)

