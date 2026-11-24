# Window masks (pixel labels that follow the photo)

Each window is 160 x 160 m of the 2026 orthophoto at 0.16 m/px (1000 px), cut into ~1,000-1,600 superpixels
(none larger than 2,500 px).

Files per window in `data/windows/<name>/`:
- `plain.jpg`: the photo, no overlay. Look at this first.
- `proposal.jpg`: overview, proposed greenhouse mask tinted magenta with a yellow outer edge, cyan grid every
  100 px with coordinates (x along the bottom, y along the left). No ids.
- `proposal_q0..q3.jpg`: the four quadrants (q0 top-left, q1 top-right, q2 bottom-left, q3 bottom-right) at 2x
  with superpixel borders and ids. The title gives the quadrant's pixel range in window coordinates.
The proposal comes from register / BAG footprints and is often wrong at edges or misses whole greenhouses.

## What is greenhouse (mask it)
Every pixel of a **walk-in greenhouse** as it appears in the photo: glass, polycarbonate or foil roof, plus
its visible side walls. Includes attached greenhouse sections, whitewashed or screened roofs, garden-centre
glass sales halls, research greenhouses.

Smooth white multi-span sections attached to a greenhouse (no glazing bars visible): treat as greenhouse
(foil or whitewashed glass) unless there is clear evidence of an opaque roof (sheet joints, roof lights,
PV, gutters / downpipes of a hall); describe them in `ambiguous`.

Provisional calls (pilot, 2026-11-15; always describe these in `ambiguous`):
- Walk-in foil tunnels (ribbed or smooth; door ends, height visible from shadow, people/paths inside): greenhouse.
  Low tunnels / rain covers over field rows or orchards (no doors, follow crop rows): not.
- Translucent / coloured canopies over garden-centre yards (no walls, open sides): not; glass sales halls: greenhouse.
- Rows of small urban storage boxes / garages with translucent roofs: not.

## What is not (leave unmasked)
Houses, sheds, offices, boiler / packing halls, opaque roofs (also with skylight strips or PV), water basins,
silos, yards, roads, vegetation, shadows next to greenhouses, crop covers / low tunnels / rain covers in the
field, bare greenhouse frames without roofing, small garden (hobby) greenhouses at houses.

## Procedure
1. Read `plain.jpg` and `proposal.jpg`. If the proposal is plainly right everywhere, skip to 3 with no changes.
2. For large areas use polygons in window pixel coordinates (read them off the cyan grid): `add_poly` /
   `remove_poly`, each a list of polygons `[[x, y], ...]`; a superpixel follows the polygon if >= 50 % of it is
   inside, so rough polygons are fine. For edges, read the quadrant zooms and use superpixel ids (`add` /
   `remove`). A superpixel that straddles a greenhouse edge: include it if more than half of it is greenhouse.
3. Run `cd /home/bob/programming/kassen && .venv/bin/python -c "from kassen.windows import finalize; finalize('<name>', add=[...], remove=[...], add_poly=[...], remove_poly=[...])"`
   (order: proposal + add_poly - remove_poly + add - remove).
4. Read `final.jpg` and, where edges matter, `final_q*.jpg`; check against `plain.jpg`. If wrong, run finalize
   again with the full corrected arguments (it always starts from the proposal).
   For a closer look anywhere: `from kassen.windows import zoom; zoom('<name>', x0, y0, x1, y1, factor=3)`
   writes `zoom.jpg` with ids for the current selection.
5. Append one JSON line to the output file given in your task:
   `{"window": "<name>", "add": [...], "remove": [...], "add_poly": [...], "remove_poly": [...], "rounds": 2,
   "edge_quality": "good|ok|poor", "ambiguous": "...", "note": "..."}`
   `edge_quality`: how well the superpixel edges follow the true greenhouse edges (poor = superpixels cut
   across greenhouse edges so no selection can match).
