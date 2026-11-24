# Labels v3: hierarchical, clean areas only (Bob 2026-11-16) — DRAFT 3 (after gold round g3; y definition unchanged)

Why: a single greenhouse/not label mixes "what structure is this" with "is it in use". The remaining model errors
are mostly the second question. v3 labels each level separately, so every level gets its own accuracy, and the
energy inventory is derived from the tree afterwards. The categories follow the data (below), not a fixed idea;
fields that agents cannot label consistently in the pilot get merged or dropped.

## Data basis (8,016 reviewer notes from rounds s1, r2, a1, dup, c1, t1, al1, d1)

Voters disagree on 6.6 % of objects overall. Themes that the notes mention, and how much more often those objects
are disputed than average:

| note mentions | notes | dispute x avg | share 'partial' |
|---|---|---|---|
| rain cover / orchard / fruit | 226 | 3.9 | 0.04 |
| blackout / dark roof | 49 | 3.7 | 0.06 |
| weeds / shrubs / trees inside | 160 | 3.7 | 0.11 |
| crop / benches visible (translucency) | 560 | 3.4 | 0.02 |
| frame / skeleton / bare hoops | 592 | 3.4 | 0.11 |
| mixed / adjacent parts | 260 | 2.4 | 0.09 |
| netting / shade cloth | 101 | 2.4 | 0.02 |
| derelict / broken / holes | 418 | 2.3 | 0.05 |
| storage / junk / vehicles | 133 | 2.3 | 0.08 |
| garden centre | 57 | 2.1 | 0.09 |
| demolished / stripped | 218 | 1.5 | 0.08 |
| halls, houses, construction, whitewash, tents, low covers, water, PV | 129-2450 | 1.0-1.4 | 0.00-0.03 |

So detail goes where the disagreement is: field covers vs walk-in, roof translucency and screens, frames, the state
of the inside, and mixed areas. Easy classes (PV, water, halls, tents, ...) stay one class `other` with a note.

## How to label

Each item is one image with four panels (see docs/REVIEW_V2.md for the panels and how to read AHN):
2026 context | 2026 8 cm detail | 2025 same area | AHN height. Judge only the area inside the yellow outline.

### 1. `clean`

true if >= 90 % of the outlined area is ONE thing in ONE state. A greenhouse with whitewashed bays next to clear
bays is still one thing in one state (use `roof: mixed`); a hall plus its yard (both `other`) is clean. If it mixes things or states (greenhouse + hall,
glazed part + bare-frame part, greenhouse + field, half demolished, half storage), set `clean: false`, describe each
part with its rough share and location in `note` (e.g. "NW 60 % glazed glasshouse, SE 40 % bare frame"), and stop. There is no `partial` label: mixed areas get re-drawn, not labelled.

### 2. `class`

- `glass_greenhouse`: walk-in structure of glass panes on a frame (Venlo, wide-span, old wooden glasshouses),
  including one whose glass is gone (see `covered`).
- `plastic_greenhouse`: walk-in structure with foil or rigid plastic: foil tunnels (span >= 4 m, or doors / paths /
  vehicles inside, or a clear shadow), plastic-sheet / polycarbonate greenhouses, including bare hoops.
- `low_cover`: covers on or just over a crop that you do not walk into: asparagus ridges, low tunnels, fleece
  (also on a wire frame), black ground-cover foil, flat glass cold frames ('platglas', 'bakken').
  Tunnels with span 2.5-4 m: `plastic_greenhouse` if there are doors / paths / vehicles inside or a shadow showing
  >= 2 m height, otherwise `low_cover`.
- `rain_cover_netting`: covers or nets on posts over orchards, soft fruit or nursery stock (rain covers, hail /
  insect / shade netting, continuous multi-bay foil roofs on posts over fruit, retracted covers), not walk-in
  buildings.
- `other`: everything else (halls, storage buildings, opaque storage / livestock tunnels on farmyards, PV fields,
  water, roads, yards, fields, houses, tents, container fields).
- PV on a greenhouse roof (Bob 2026-11-18: still a heated greenhouse, counts): if the structure underneath is a
  greenhouse (glazing bars or glass strips between the PV rows, gutter spacing of a greenhouse, speckled AHN, greenhouse
  in 2025), label the greenhouse class and use `roof: pv`, also when PV covers (almost) the whole roof. PV on a hall
  or barn stays `other`.
  Name it in `note`.
- `no_data`: the photo is blank / white, or the outline is a thin sliver along a photo-tile edge or a ragged
  fragment that does not trace any object. These are excluded from training and evaluation.
- Glass on non-horticultural buildings (atria, verandas, conservatories, pool houses, canopies, glass roofs of
  offices / stations / shops): `other`. Translucent-roofed sheds and halls on farm or industrial yards with no crop
  visible: `other`.
- Removed structures: if the outline traces a structure that was there in 2025 (or only in AHN) and is gone in
  2026, `class` is that structure's class and `changed: removed`; leave the other attributes null.

### 3. Attributes (only for `glass_greenhouse` / `plastic_greenhouse`, otherwise null; `changed` for every class)

- `covered`: true if >= 90 % of the roof is glazed / covered; false if it is (mostly) a bare frame or hoops.
- `broken`: true if there are visible holes beyond a few panes (more than ~1 % of the roof, or any cluster of
  missing panes): missing / broken panes, torn or flapping foil. Open roof vents are not holes.
  null if `covered` is false.
- `roof`: what the roof looks like in the 8 cm detail: `clear` (you can see what is underneath), `whitewash_screen`
  (whitewash, chalk, energy / shade screens), `dark_blackout` (dark screens or blackout), `diffuse` (milky foil or
  polycarbonate: normal for plastic, you just cannot see through), `opaque_dirty` (dirty / greyed glass you cannot see
  through; judge on the shaded slopes, sunlit slopes always look white), `mixed` (bays in different states; say which in `note`), `none` (bare frame), `pv` (PV modules on most of the roof).
- `inside`: what is under the roof, only if you can see it: `crop` (crop rows, plants on benches, cultivation
  equipment), `empty_clean` (empty but maintained floor, benches, concrete), `bare_soil` (bare soil, can't tell prepared from
  neglected), `weeds` (weeds, shrubs, trees, dead vegetation),
  `junk_storage` (rubble, junk, stored vehicles / caravans / goods), `not_visible`.
- `changed` (every class): vs 2025: `same`, `new` (not there in 2025), `removed` (there in 2025, gone or stripped in 2026), `recovered` (bare frame / hoops in 2025, covered in 2026), `unclear`.
  A structure stripped to its frame since 2025: class of the structure, `covered: false`, `roof: none`, `changed: removed`.

`confidence`: low / medium / high for the whole item.

## Output

One JSON line per item:
`{"item": 7, "clean": true, "class": "glass_greenhouse", "covered": true, "broken": false, "roof": "clear",
"inside": "crop", "changed": "same", "confidence": "high", "note": "..."}`

## Non-homogeneous areas (clean = false)

Not labelled, but split: (1) the area goes through the window tool (src/kassen/windows.py: SLIC superpixels, an
agent assigns each superpixel to a part, GrabCut edge refinement); (2) every part becomes its own object and gets a
normal v3 label; (3) the segmenter is trained on the part masks with more than one class, so its polygons split at
those boundaries by themselves. Evaluation counts each part; area-weighted for split objects.

## Use

Bob 2026-11-16: derelict glasshouses don't count; glasshouses used for storage (caravans, boats, goods) don't
count. The rest of the energy rule is fixed once per-field accuracy is known.

## Use (fixed with Bob after the pilot)

Each field gets its own agreement and, on gold, its own accuracy. "Energy-relevant greenhouse" is then a rule on the
tree (e.g. walk-in greenhouse, covered, not removed, inside not weeds / junk_storage), chosen once the per-field
accuracy is known.

## Pilot p3 (2026-11-16): 120 gold objects >= 500 m2 (70 % hard / error cases), 3 blind passes

| field | items | pairwise agree | unanimous | Fleiss kappa |
|---|---|---|---|---|
| clean | 120 | 0.967 | 0.950 | 0.70 |
| class | 110 | 0.921 | 0.882 | 0.85 |
| walk-in greenhouse (y/n) | 110 | 0.945 | 0.918 | 0.85 |
| covered | 77 | 1.000 | 1.000 | 1.00 |
| broken | 77 | 0.965 | 0.948 | 0.67 |
| roof | 74 | 0.833 | 0.770 | 0.74 |
| inside | 77 | 0.887 | 0.844 | 0.78 |
| changed | 81 | 1.000 | 1.000 | 1.00 |

Main confusions: roof clear/opaque_dirty (milky foil -> `diffuse` added), clear/whitewash (-> `mixed` added);
inside crop/not_visible, empty/not_visible (soil -> `bare_soil` added); class glass/other (removed greenhouses ->
removed rule), glass/plastic, glass/rain cover. Draft 2 adds the fixes above. 75 'SCHEME:' remarks.
Found: glasshouses used for caravan / boat storage are a whole group (5 of 120, unanimous `junk_storage`) that the
old scheme labelled greenhouse.
