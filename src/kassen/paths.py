"""Where things live. Models (runs/) and training data (data/train/) are in the repo; bulk working data (2026
orthophoto tiles, WMS cache, national predictions and crops, temporary AHN downloads) lives under KASSEN_WORK
(default <repo>/work), external inputs under KASSEN_WORK/sources (see README)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = Path(os.environ.get('KASSEN_WORK', ROOT / 'work'))
TRAIN = ROOT / 'data' / 'train'
