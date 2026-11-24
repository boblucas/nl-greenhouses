# kassen — glass greenhouses in use in the Netherlands (2026)

A national inventory of glass greenhouses **in use** (heated horticulture; purpose: energy use) from the 2026 PDOK
aerial photos, enriched with height, heat-buffer tanks, engine-house signs and build year.

Final product: `data/product/nl_glass_greenhouses_2026.parquet` — 12,932 detected objects ≥ 500 m²
(EPSG:28992), of which **7,058 glass greenhouses in use (status ok), 12,872 ha**. Provenance, decision rules and
accuracy are stored in the parquet metadata (`kassen:*` keys).

## Pipeline

```
2026 orthophoto (8 cm) ──► 16 cm tiles ──► detector (UNet) ──► polygons per 1 km tile ──► national merge
                                                                                              │
     agent review (3 blind votes) for uncertain / sampled objects ◄── classifier (two-view CNN) ◄┘
                                                                                              │
     enrichment: AHN heights · buffer tanks · engine house · build year · BAG · gemeente ──► product parquet
```

| step | code | output |
|---|---|---|
| 1. imagery: 8 cm → 16 cm tiles (PDOK object storage; WMS fallback) | `tools/national_fetch.py`, `tools/national_wms.py` | `$KASSEN_WORK/ortho2026_16/` |
| 2. detection: segmentation per 1 km tile | `python -m kassen.infer runs/v4/best.pt <out> --src16` | per-tile png + polygons |
| 3. merge across tile borders, registers, garden centres | `tools/collect_nl.py`, `tools/osm_garden_centre.py` | `data/product/nl_v4_detections.parquet` |
| 4. object classification "glass greenhouse in use" | `tools/objcls_nat.py … runs/objcls_v7` | `data/product/nl_v4_scores.parquet` |
| 5. agent review of uncertain objects + random audit | `tools/nat_review.py`, `tools/p4_sample.py`, `tools/p4_eval.py` | `labels/audit/n1_*`, `p4_*`, `data/product/accuracy.json` |
| 6. split mixed objects into clean parts | `tools/split_prepare.py` | `labels/audit/split1_*` |
| 7. heights (newest AHN: AHN6 → AHN5 → AHN4) | `tools/heights.py` (`kassen.ahn6`) | `data/product/heights.parquet` |
| 8. heat-buffer tanks + shape model + agent check | `tools/tanks.py`, `tank_shape.py`, `tank_model.py`, `tank_confirm.py` | `data/product/buffer_tanks.parquet` |
| 9. engine-house signs at tank sites | `tools/engine_sheets.py`, `engine_merge.py` (spec `docs/ENGINE.md`) | columns in `buffer_tanks.parquet` |
| 10. build year: photo 2016–2026 + AHN1–6 timeline per object | `tools/ahn_epochs.py`, `year_strips.py`, `buildyear_merge.py` (spec `docs/BUILDYEAR.md`) | `data/product/build_year.parquet` |
| 11. product | `tools/build_product.py --min 500` | `data/product/nl_glass_greenhouses_2026.parquet` |

Agent review = image sheets judged by LLM agents with the written rules in `docs/` (labels in `labels/audit/`);
Bob's own decisions are in `labels/audit/*_bob.csv`.

## Models (best)

| model | file | what |
|---|---|---|
| **detector v4** | `runs/v4/best.pt` | UNet, ConvNeXt-Base encoder (timm via segmentation-models-pytorch), 16 cm RGB, binary greenhouse mask. Trained 12k steps, batch 4, crop 960, EMA 0.999, on 389 labelled 8 cm windows (split `data/windows/split_v2.csv`) + 2,750 partial-label patches (share 0.4). |
| **classifier v7** | `runs/objcls_v7/s{1,2,3}.pt` (3 seeds, averaged) | two-view convnext_tiny (whole object + 8 cm detail, RGB + object mask), multi-head: output 0 = glass greenhouse in use; auxiliary heads class / covered / inside / changed (`docs/LABELS_V3.md`). Trained 20 epochs on `data/audit/tree_v3.csv`. |

Measured (gold national test set, objects ≥ 1000 m², `tools/gold_v3_eval.py`): v4 + v7 F1 **0.962**; with agent
review of the uncertain band 0.98–0.99. National audit (`data/product/accuracy.json`): precision of model positives
≥ 1000 m² 91 % (96 % by area); corrected national area 12,599 ha (CBS 2025 cultivated glass: 10,029 ha — the gap is
definitional: CBS counts cultivated area, we count roofed glass).

## Training data (in `data/train/`)

| folder | content | used by |
|---|---|---|
| `windows/<name>.npz` | 560 8 cm windows, labelled by LLM agents (proposal mask corrected per `docs/WINDOWS.md`, then GrabCut-refined; not hand-drawn): `rgb`, `mask`, `valid` (+ `ignore`) | `python -m kassen.train` |
| `patches/<id>.npz` | 2,750 partial-label patches at 16 cm: `rgb`, `mask`, `weight` (0 = unknown) | `--patches data/train/patches` |
| `objcls/<id>.npz` + `index.parquet` | 1,677 two-view object crops (training `tr_*`, `al1_*`; gold test `gold_*`) | `tools/objcls.py --tree data/audit/tree_v3.csv` |

Labels behind the crops: `data/audit/tree_v3.csv` (consensus of 3 blind votes, `tools/v3_consensus.py`), gold set
`data/audit/g3_tree.csv`. Window split by 10 km blocks: `data/windows/split_v2.csv`.

## Install

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -e .
```
The models were trained on one RTX 4090 (24 GB); a CUDA GPU is needed for training.

## Reproduce the models

```bash
# detector v4 (the original run took 43 min on an RTX 4090)
python -m kassen.train --run runs/v4_retrain --steps 12000 --batch 4 --crop 960 --ema 0.999 \
    --patches data/train/patches --patch_share 0.4
# classifier v7 (3 seeds)
for s in 1 2 3; do python tools/objcls.py $s --epochs 20 --tree data/audit/tree_v3.csv --out runs/objcls_v7_retrain; done
```

## Run on new imagery

```bash
export KASSEN_WORK=/big/disk/kassen          # tiles, caches, predictions (default: ./work)
python tools/national_fetch.py --workers 12   # 2026 8 cm -> 16 cm tiles (resumable); tools/national_wms.py as fallback
python -m kassen.infer runs/v4/best.pt $KASSEN_WORK/pred/v4_nl --src16
python tools/collect_nl.py $KASSEN_WORK/pred/v4_nl data/product/nl_v4_detections.parquet
python tools/objcls_nat.py data/product/nl_v4_detections.parquet runs/objcls_v7 --min 500
python tools/build_product.py --min 500
```
External inputs for `build_product.py` (not in the repo, large): BAG `bag-light.gpkg` and the rooftop-PV building
table, under `$KASSEN_WORK/sources/` (override the PV file with `KASSEN_PV_BUILDINGS`).

## Product columns (main)

- **decision**: `glass_in_use`, `decided_by` (model / agents / agents_split / agents_ngh), `status` (ok / garden_centre /
  mixed / non_horticultural), `p_classifier`, agent votes and labels (`agent_*`, `notes`).
- **location**: `gemeente`, `province`, `lat`, `lon`, `tile_x`, `tile_y`, `geometry` (RD New).
- **registers**: `in_register` (TOP10NL / OSM), `garden_centre` (OSM), `bag_ids`, `bag_bouwjaar_min`, `pv_roof`, `pv_share`.
- **height** (newest AHN): `ahn_h50_gt2m`, `ahn_h90`, `ahn_h99`, `ahn_share_gt2m`, `ahn_newer`, `ahn_source`.
- **buffer tanks** (≤ 150 m): `n_tanks`, `tank_volume_m3`, `tank_diameters_m`, `tank_ids`, `engine_signs`.
- **engine house**: `engine_house`, `n_stacks`, `cooler_fans`, `plume`, `gas_station`, `co2_tank`, `biomass`.
- **build year**: `by_first_seen`, `by_older`, `by_last_absent` (build year in (`by_last_absent`, `by_first_seen`]),
  `by_source`, `by_construction_year`, `by_before`, `by_confidence`, `by_note`, `by_flag_not_gh`.

## Known limits

- Build year and engine signs are single agent judgements; AHN1 (1996–2002) is sparse, so "absent in AHN1" is weak.
- Tanks are detected in the newest AHN; tanks built after the flight are missed.
- 7 objects remain "unclear" after the non-greenhouse reviews (3 in ngh1, 4 in ngh2); 5 research greenhouses on institutional buildings count
  as greenhouses.

## What is in git

Everything is tracked, binaries included (models, training data, product parquets, split masks; ~14 GB), and every
file is < 100 MB, so the repo can be pushed to GitHub without LFS. Large files are stored losslessly
(`src/kassen/store.py`):
- `runs/v4/best.pt/` - the detector state dict in 5 shards (`part-00.pt` ... `part-04.pt`, ≤ 89 MB).
- `runs/objcls_v7/s{1,2,3}.pt` - one file per seed (93.9 MB) in a packed format: float32 weights split into byte planes
  + xz (raw torch.save was 111.5 MB). Not readable by `torch.load`; use `kassen.store.load_state(path)`.
- `data/product/nl_v4_detections.parquet/`, `nl_glass_greenhouses_2026.parquet/` - directories of parquet parts
  (< 90 MB each); `geopandas.read_parquet(<dir>)` / `pandas` / `pyarrow` read them as one table; every part carries the
  `kassen:*` metadata.

`kassen.store.load_state` reads all three model forms (plain file, packed file, shard directory); `infer.py` and
`objcls_model.load_models` use it, so the commands above work unchanged. Verified: bit-identical tensors, identical
detector probability map on a test tile, identical classifier scores on 300 gold objects, identical product tables.
Only `work/` (bulk working data) is ignored.
The Gelderland pilot candidate generator (`kassen.candidates.build`) needs BAG/TOP10 Gelderland extracts that are
not included; the national pipeline does not use it.

## Layout

```
src/kassen/   library: imagery (PDOK WMS, remote COG reads), AHN (ahn6), training/inference, review sheets, paths
tools/        pipeline scripts (one step each; docstring at the top says inputs/outputs)
runs/         best models (v4 detector, objcls_v7 classifier)
data/train/   training data      data/audit/  review items + consensus tables      data/product/  outputs
data/sources/ small source tables (gemeenten, OSM garden centres, AHN tile indexes)
labels/       all agent / human labels (jsonl, csv)          docs/  labelling and review rules
```
