"""Greenhouse segmenter v1: UNet + ConvNeXt-B on window masks, 16 cm/px.

python -m kassen.train --run runs/v1 --steps 8000     (writes log.jsonl, best.pt, last.pt, test.json)
Labels: data/train/windows/<window>.npz (8 cm), split data/windows/split_v2.csv (10 km blocks; v4 was trained on split_v2).
Pixels within EDGE px of a mask edge and pixels without imagery are ignored in loss and metrics.
"""
import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from .paths import TRAIN

ROOT = Path(__file__).resolve().parents[2]
DATA = TRAIN / 'windows'
SCALE = 2          # 8 cm -> 16 cm
CROP = 512
EDGE = 2           # ignore band (px at 16 cm) on each side of a mask edge
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


def nodata(rgb, k=31):
    """No-data: >= 5 m blobs of (near) exact white; whitewashed roofs are textured and survive the opening."""
    m = (rgb.min(2) >= 254).astype(np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((k, k), np.uint8)) > 0


def load(name):
    d = np.load(DATA / f'{name}.npz')
    h, w = d['mask'].shape
    rgb = cv2.resize(d['rgb'], (w // SCALE, h // SCALE), interpolation=cv2.INTER_AREA)
    m = cv2.resize(d['mask'].astype(np.float32), (w // SCALE, h // SCALE), interpolation=cv2.INTER_AREA)
    valid = cv2.resize(d['valid'].astype(np.uint8), (w // SCALE, h // SCALE), interpolation=cv2.INTER_NEAREST) > 0
    valid &= ~nodata(rgb)                         # large exact-white areas = no data (not whitewash)
    mask = (m >= 0.5).astype(np.uint8)
    k = np.ones((2 * EDGE + 1, 2 * EDGE + 1), np.uint8)
    band = cv2.dilate(mask, k) != cv2.erode(mask, k)
    o = ROOT / 'data/audit/overrides' / f'{name}.npz'
    if o.exists() and os.environ.get('KASSEN_OVERRIDES', '1') == '1':   # blind-audit corrections (tools/apply_audit.py)
        o = np.load(o)
        mask[o['set1']] = 1
        mask[o['set0']] = 0
        band = cv2.dilate(mask, k) != cv2.erode(mask, k)
        band |= o['ignore']
    weight = (valid & ~band).astype(np.float32)
    return rgb, mask, weight


SPLIT = os.environ.get('KASSEN_SPLIT', 'data/windows/split_v2.csv')


def load_patches(d):
    """Partial-label patches (tools/sample_patches.py): rgb, mask, weight at 16 cm."""
    out = []
    for f in sorted(Path(d).glob('*.npz')):
        z = np.load(f)
        out.append((z['rgb'], z['mask'], z['weight']))
    return out


def windows(split):
    s = pd.read_csv(ROOT / SPLIT)
    names = [n for n in s[s.split == split].name if (DATA / f'{n}.npz').exists()]
    return names


class Crops(torch.utils.data.Dataset):
    def __init__(self, items, n, seed=0, patches=(), patch_share=0.0):
        self.items, self.n = list(items) + list(patches), n
        self.nwin, self.patch_share = len(items), patch_share
        self.pos = [np.argwhere(m[::8, ::8]) * 8 for _, m, _ in items] + \
                   [np.argwhere(w[::8, ::8] > 0) * 8 for _, _, w in patches]

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = np.random.default_rng((i, int(time.time() * 1e6) % 2**31))
        patch = len(self.items) > self.nwin and rng.random() < self.patch_share
        k = rng.integers(self.nwin, len(self.items)) if patch else rng.integers(self.nwin)
        rgb, m, w = self.items[k]
        H, W = m.shape
        if len(self.pos[k]) and (patch or rng.random() < 0.5):   # windows: half the crops near greenhouse; patches: on the object
            cy, cx = self.pos[k][rng.integers(len(self.pos[k]))]
            y0 = int(np.clip(cy - rng.integers(CROP), 0, H - CROP)); x0 = int(np.clip(cx - rng.integers(CROP), 0, W - CROP))
        else:
            y0, x0 = rng.integers(H - CROP + 1), rng.integers(W - CROP + 1)
        sl = (slice(y0, y0 + CROP), slice(x0, x0 + CROP))
        x, y, ww = rgb[sl].astype(np.float32), m[sl].astype(np.float32), w[sl]
        r = rng.integers(4)
        x, y, ww = np.rot90(x, r), np.rot90(y, r), np.rot90(ww, r)
        if rng.random() < 0.5:
            x, y, ww = x[:, ::-1], y[:, ::-1], ww[:, ::-1]
        x = x * rng.uniform(0.8, 1.2) + rng.uniform(-20, 20)          # brightness / contrast jitter
        x = (x - MEAN) / STD
        return (torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))),
                torch.from_numpy(np.ascontiguousarray(y))[None], torch.from_numpy(np.ascontiguousarray(ww))[None])


def model():
    return smp.Unet('tu-convnext_base', encoder_weights='imagenet', classes=1)


@torch.no_grad()
def predict(net, rgb, tile=1024):
    """Probability map for a whole window (padded to a multiple of 32)."""
    H, W = rgb.shape[:2]
    ph, pw = (-H) % 32, (-W) % 32
    x = np.pad((rgb.astype(np.float32) - MEAN) / STD, ((0, ph), (0, pw), (0, 0)), mode='reflect')
    x = torch.from_numpy(x.transpose(2, 0, 1))[None].cuda()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        p = torch.sigmoid(net(x).float())
    return p[0, 0, :H, :W].cpu().numpy()


def metrics(items, probs, thr=0.5):
    tp = fp = fn = 0
    for (rgb, m, w), p in zip(items, probs):
        v = w > 0
        pr = p >= thr
        tp += int((pr & (m > 0) & v).sum()); fp += int((pr & (m == 0) & v).sum()); fn += int((~pr & (m > 0) & v).sum())
    iou = tp / max(tp + fp + fn, 1)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    return dict(iou=iou, f1=f1, precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='runs/v1')
    ap.add_argument('--steps', type=int, default=8000)
    ap.add_argument('--batch', type=int, default=12)
    ap.add_argument('--eval_every', type=int, default=1000)
    ap.add_argument('--patches', default='')
    ap.add_argument('--patch_share', type=float, default=0.3)
    ap.add_argument('--crop', type=int, default=512)
    ap.add_argument('--ema', type=float, default=0.0, help='EMA decay of weights (0 = off); eval/checkpoints use EMA')
    a = ap.parse_args()
    global CROP
    CROP = a.crop
    run = ROOT / a.run
    run.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    tr = [load(n) for n in windows('train')]
    va_names = windows('val')
    va = [load(n) for n in va_names]
    print(f'train {len(tr)} windows, val {len(va)}', flush=True)
    pt = load_patches(a.patches) if a.patches else []
    print(f'patches {len(pt)}', flush=True)
    dl = torch.utils.data.DataLoader(Crops(tr, a.steps * a.batch, patches=pt, patch_share=a.patch_share if pt else 0.0),
                                     batch_size=a.batch, num_workers=8,
                                     persistent_workers=True, drop_last=True)
    net = model().cuda()
    ema = None
    if a.ema:
        import copy
        ema = copy.deepcopy(net).eval()
        for q in ema.parameters():
            q.requires_grad_(False)
    enc = [p for n, p in net.named_parameters() if n.startswith('encoder')]
    rest = [p for n, p in net.named_parameters() if not n.startswith('encoder')]
    opt = torch.optim.AdamW([{'params': enc, 'lr': 1e-4}, {'params': rest, 'lr': 3e-4}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[1e-4, 3e-4], total_steps=a.steps, pct_start=0.05)
    best, t0 = -1, time.time()
    log = open(run / 'log.jsonl', 'a')
    for step, (x, y, w) in enumerate(dl, 1):
        x, y, w = x.cuda(non_blocking=True), y.cuda(non_blocking=True), w.cuda(non_blocking=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            z = net(x).float()
        bce = (F.binary_cross_entropy_with_logits(z, y, reduction='none') * w).sum() / w.sum().clamp(min=1)
        p = torch.sigmoid(z) * w
        dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + (y * w).sum() + 1)
        loss = bce + dice
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if ema is not None:
            with torch.no_grad():
                for pe, pn in zip(ema.parameters(), net.parameters()):
                    pe.lerp_(pn, 1 - a.ema)
                for be, bn in zip(ema.buffers(), net.buffers()):
                    be.copy_(bn)
        if step % 50 == 0:
            r = dict(step=step, loss=float(loss), bce=float(bce), dice=float(dice), sec=round(time.time() - t0))
            log.write(json.dumps(r) + '\n'); log.flush()
        if step % a.eval_every == 0 or step == a.steps:
            ev = ema if ema is not None else net
            net.eval()
            m = metrics(va, [predict(ev, rgb) for rgb, _, _ in va])
            net.train()
            r = dict(step=step, val=m, sec=round(time.time() - t0))
            log.write(json.dumps(r) + '\n'); log.flush()
            print(r, flush=True)
            torch.save(ev.state_dict(), run / 'last.pt')
            if m['iou'] > best:
                best = m['iou']
                torch.save(ev.state_dict(), run / 'best.pt')
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
