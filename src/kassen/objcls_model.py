"""Two-view object classifier: model, crop rendering and scoring for arbitrary polygons (see tools/objcls.py)."""
from pathlib import Path

import cv2
import numpy as np
import rasterio.features
import timm
import torch
import torch.nn as nn
from rasterio.transform import from_bounds

from .trainset import read_window
from .store import load_state

P = 448
MEAN = np.array([0.485, 0.456, 0.406, 0.5], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225, 0.5], np.float32) * 255


class Net(nn.Module):
    def __init__(self, pretrained=False, nout=1):
        super().__init__()
        self.enc = timm.create_model('convnext_tiny', pretrained=pretrained, in_chans=4, num_classes=0)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(2 * self.enc.num_features, nout))

    def forward(self, a, b):
        return self.head(torch.cat([self.enc(a), self.enc(b)], 1))[:, 0]   # output 0 = target (tree runs: aux heads after)


def _view(g, b, reader):
    rgb, valid = reader(b)
    rgb = cv2.resize(rgb, (P, P), interpolation=cv2.INTER_AREA)
    m = rasterio.features.rasterize([g], (P, P), transform=from_bounds(*b, P, P)).astype(np.uint8)
    return np.concatenate([rgb, m[..., None] * 255], -1), float(valid.mean())


def crops(g, reader=read_window):
    """(whole view, 8 cm detail view) uint8 HxWx4, or None when imagery is mostly missing."""
    x0, y0, x1, y1 = g.bounds
    s = max(40.0, 1.25 * max(x1 - x0, y1 - y0))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    a, va = _view(g, (cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2), reader)
    p = g.representative_point()
    b, vb = _view(g, (p.x - 17.92, p.y - 17.92, p.x + 17.92, p.y + 17.92), reader)
    return None if min(va, vb) < 0.3 else (a, b)


def load_models(run_dir):
    nets = []
    for f in sorted(Path(run_dir).glob('s*.pt')):
        sd = load_state(f, 'cuda')               # file or shard directory (kassen.store)
        n = Net(nout=sd['head.1.weight'].shape[0]).cuda().eval()
        n.load_state_dict(sd)
        nets.append(n)
    return nets


@torch.no_grad()
def score(nets, pairs, batch=16):
    """Mean greenhouse probability over models and 4 flips/rotations."""
    out = []
    norm = lambda v: torch.from_numpy(np.stack([((x.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1) for x in v])).cuda()
    for k in range(0, len(pairs), batch):
        a = norm([p[0] for p in pairs[k:k + batch]])
        b = norm([p[1] for p in pairs[k:k + batch]])
        tot = 0
        for n in nets:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                for f in (lambda x: x, lambda x: x.flip(-1), lambda x: x.flip(-2), lambda x: x.rot90(1, (2, 3))):
                    tot = tot + torch.sigmoid(n(f(a), f(b)).float())
        out.append((tot / (4 * len(nets))).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)
