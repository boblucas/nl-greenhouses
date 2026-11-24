"""Two-view object classifier (whole object + 8 cm detail, each RGB + mask) -> greenhouse probability.

python tools/objcls.py <seed> [--epochs 15]  -> runs/objcls/s<seed>.pt, runs/objcls/s<seed>_test.parquet (gold test preds)
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from kassen.paths import TRAIN  # noqa: E402

SEED = int(sys.argv[1])
EPOCHS = int(sys.argv[sys.argv.index('--epochs') + 1]) if '--epochs' in sys.argv else 15
D = TRAIN / 'objcls'
OUT = Path(sys.argv[sys.argv.index('--out') + 1]) if '--out' in sys.argv else Path('runs/objcls')
OUT.mkdir(parents=True, exist_ok=True)
MEAN = np.array([0.485, 0.456, 0.406, 0.5], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225, 0.5], np.float32) * 255
idx = pd.read_parquet(D / 'index.parquet')
if '--relabel' in sys.argv:                     # consensus training labels (data/audit/t1_relabel.csv; -1 = drop)
    rl = pd.read_csv(sys.argv[sys.argv.index('--relabel') + 1]).set_index('id').new
    m = idx.id.isin(rl.index)
    idx.loc[m, 'y'] = rl.reindex(idx.id[m]).values
    idx = idx[idx.y >= 0].reset_index(drop=True)
if '--extra' in sys.argv:                       # extra labelled training objects (id, y, m2), e.g. active learning
    ex = pd.read_csv(sys.argv[sys.argv.index('--extra') + 1]).assign(split='train')
    idx = pd.concat([idx, ex[ex.y >= 0][['id', 'y', 'split', 'm2']]], ignore_index=True)
V3 = '--view3' in sys.argv                       # third view: 2025 RGB + AHN height (tools/objcls_view3.py)
TREE = None                                      # --tree csv (tools/v3_consensus.py): y = glass in use + aux targets
AUX = [('cls', 5), ('covered', 1), ('inside', 6), ('changed', 5)]
if '--tree' in sys.argv:
    TREE = pd.read_csv(sys.argv[sys.argv.index('--tree') + 1]).set_index('id')     # replaces --relabel / --extra
    idx = pd.DataFrame({'id': TREE.index, 'y': TREE.y.values, 'm2': TREE.m2.values,
                        'split': np.where(TREE.index.str.startswith('gold_'), 'test', 'train')})
    idx = idx[[(D / f'{i}.npz').exists() for i in idx.id]].reset_index(drop=True)    # blank photos have no crop
    if 'walk' in TREE.columns:                   # tools/tree_extend.py: partial labels (y = -1 unknown) + walk-in head
        AUX = AUX + [('walk', 1)]
torch.manual_seed(SEED)
np.random.seed(SEED)
PATCH = '--patches' in sys.argv                 # extra 8 cm detail patches (tools/objcls_patches.py) as view-2 choices
X, P = {}, {}
norm = lambda v: ((v.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1)   # images kept as uint8, normalised on use
for i in idx.id:
    z = np.load(D / f'{i}.npz')
    X[i] = tuple(z[k] for k in (('a', 'b', 'c') if V3 else ('a', 'b')))
    if PATCH and (D / 'patches' / f'{i}.npz').exists():
        P[i] = np.load(D / 'patches' / f'{i}.npz')['p']
tr, te = idx[idx.split == 'train'], idx[idx.split == 'test']


class DS(torch.utils.data.Dataset):
    def __init__(self, df, aug):
        self.ids, self.ys, self.aug = list(df.id), list(df.y), aug
        self.t = (TREE.reindex(df.id)[[k for k, _ in AUX]].fillna(-1).values.astype(np.float32) if TREE is not None else None)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, k):
        vs = list(X[self.ids[k]])
        if self.aug and self.ids[k] in P and np.random.randint(4):           # 3 of 4 times: another detail patch
            vs[1] = P[self.ids[k]][np.random.randint(len(P[self.ids[k]]))]
        vs = [norm(v) for v in vs]
        if self.aug:
            out = []
            r, fl = np.random.randint(4), np.random.rand() < 0.5
            for j, v in enumerate(vs):
                v = np.rot90(v, r if j != 1 else np.random.randint(4), axes=(1, 2))   # whole + 3rd view rotate together
                if (fl if j != 1 else np.random.rand() < 0.5):
                    v = v[:, :, ::-1]
                v = v.copy()
                v[:3] = v[:3] * np.random.uniform(0.85, 1.15) + np.random.uniform(-0.15, 0.15)
                out.append(v)
            vs = out
        y = torch.tensor(float(self.ys[k])) if self.t is None else torch.from_numpy(np.r_[float(self.ys[k]), self.t[k]])
        return tuple(torch.from_numpy(np.ascontiguousarray(v)) for v in vs) + (y,)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = timm.create_model('convnext_tiny', pretrained=True, in_chans=4, num_classes=0)
        self.enc3 = timm.create_model('convnext_tiny', pretrained=True, in_chans=4, num_classes=0) if V3 else None
        nout = 1 + (sum(n for _, n in AUX) if TREE is not None else 0)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear((3 if V3 else 2) * self.enc.num_features, nout))

    def forward(self, a, b, c=None):
        f = [self.enc(a), self.enc(b)] + ([self.enc3(c)] if V3 else [])
        z = self.head(torch.cat(f, 1))
        return z.squeeze(1) if z.shape[1] == 1 else z


net = Net().cuda()
dl = torch.utils.data.DataLoader(DS(tr, True), batch_size=12, shuffle=True, num_workers=4, drop_last=True)
opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=0.05)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-4, total_steps=EPOCHS * len(dl), pct_start=0.1)
t0 = time.time()
for ep in range(EPOCHS):
    net.train()
    for *vs, y in dl:
        with torch.autocast('cuda', dtype=torch.bfloat16):
            z = net(*[v.cuda() for v in vs]).float()
        y = y.cuda()
        if TREE is None:
            loss = F.binary_cross_entropy_with_logits(z, y)
        else:                                    # main target + 0.3 x masked auxiliary heads (-1 = not applicable)
            m0 = y[:, 0] >= 0                    # y = -1: target unknown (partial label)
            loss = F.binary_cross_entropy_with_logits(z[m0, 0], y[m0, 0]) if m0.any() else z.sum() * 0
            o = 1
            for j, (_, n) in enumerate(AUX, 1):
                t = y[:, j]
                if n == 1:
                    m = t >= 0
                    if m.any():
                        loss = loss + 0.3 * F.binary_cross_entropy_with_logits(z[m, o], t[m])
                elif (t >= 0).any():
                    loss = loss + 0.3 * F.cross_entropy(z[:, o:o + n], t.long(), ignore_index=-1)
                o += n
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
torch.save(net.state_dict(), OUT / f's{SEED}.pt')
net.eval()
ps = []
with torch.no_grad():
    for k in range(0, len(te), 16):
        ids = te.id.iloc[k:k + 16]
        acc = 0
        for c in range(4 if PATCH else 1):          # c > 0: replace the detail view by extra patch c-1 (if present)
            vs = [torch.from_numpy(np.stack([norm(P[i][c - 1] if (j == 1 and c and i in P) else X[i][j]) for i in ids])).cuda()
                  for j in range(len(X[ids.iloc[0]]))]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                acc = acc + sum(torch.sigmoid(net(*[f(v) for v in vs]).float().reshape(len(ids), -1)[:, 0])
                                for f in (lambda x: x, lambda x: x.flip(-1), lambda x: x.flip(-2), lambda x: x.rot90(1, (2, 3)))) / 4
        ps.append((acc / (4 if PATCH else 1)).cpu().numpy())
te = te.assign(p=np.concatenate(ps))
te.to_parquet(OUT / f's{SEED}_test.parquet')
big = te[te.m2 >= 1000]
print(f'seed {SEED} {time.time() - t0:.0f}s AUC all {roc_auc_score(te.y, te.p):.4f} >=1000 {roc_auc_score(big.y, big.p):.4f}')
