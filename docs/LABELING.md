# Visual labelling rules (contact sheets)

Truth is what the 2026 PDOK orthophoto shows. Each case has two panels: left a context
view with the footprint outlined in **yellow** (thin yellow line with a black halo; a BAG building, or a
register polygon) and a 20 m scale bar; right a close-up at near-native resolution (~8 cm) around a point
inside the footprint, with a 2 m scale bar. The header gives the case id and the footprint area. Judge only
what lies inside the yellow outline; the surroundings are context. Only the yellow outline is ours: any other
coloured shape is part of the photo.

## label (one per case)

| label | meaning |
|---|---|
| `glass` | Walk-in greenhouse with a rigid transparent roof (glass or polycarbonate): commercial Venlo / wide-span glasshouses, old glasshouses, hobby greenhouses, glass sales halls of garden centres, research greenhouses. Whitewashed (chalked) roofs, drawn screens or PV on part of the roof are still `glass`. |
| `foil` | Walk-in plastic-film greenhouse: polytunnels (arched hoops covered with film) and multi-span foil greenhouses. Milky, uniform, often slightly wrinkled; spans usually 5-10 m. |
| `cover` | Crop covering that is not a walk-in building: low tunnels, rain / hail covers over orchards or strawberries in the field, shade nets, table-top covers. |
| `frame` | Greenhouse structure without roofing (skeleton), being built or being demolished. |
| `not` | The outlined object is not a greenhouse: house, barn, shed, industrial hall (also with skylight strips or PV), silo, water basin, bare ground, vegetation. |
| `unsure` | Cannot decide; say why in `note`. |

Look-alikes that are `not`: industrial roofs with rows of translucent skylight strips (opaque roof between
the strips), PV arrays (dark blue / black panels in a regular grid), conservatories / glass extensions of
houses and offices, canopies over car parks, light-coloured corrugated roofs, plastic-wrapped silage.
Signs of `glass`: plants, benches or paths visible through the roof, reflections, thin regular gutter lines
(~3-4 m apart on Venlo), glazing bars, a whole roof that is translucent.

## hard cases

- **foil vs. whitewashed glass**: use the close-up. Glass has straight glazing bars / gutters in a regular
  pattern (Venlo: gutters ~3.2-4.8 m apart with ridge lines in between, often several small panes per span),
  flat facets and crisp reflections. Foil has smooth arched spans with a shading gradient across each arch,
  no glazing bars, often wrinkles or flapping ends, spans 5-10 m. If it stays ambiguous, pick the more likely
  of the two with `conf: low` and note `glass/foil` (do not use `unsure` for this).
- **derelict glasshouse** with many panes missing: `frame` (Bob's review, 2026-11-15); `glass` only when the
  roof is essentially intact.
- **roof not visible** (tree canopy, deep shade): `not` unless a greenhouse is clearly visible (Bob's review).
- **outline mostly yard / misaligned**: label what is inside the outline; `frac` carries the share. If the
  outline is clearly offset from the building it belongs to (a few metres), judge that building.
- **very small outlines** (< ~10 m2): use the close-up; a garden greenhouse is `glass` / `hobby`. If the roof
  cannot be seen (shade, trees), `unsure`.

## other fields

- `frac`: share of the outlined area covered by the labelled greenhouse type, 0.0-1.0 in steps of 0.1
  (`not` -> 0.0). A building that is half glasshouse, half barn -> `glass`, 0.5.
- `conf`: `high` (would bet 20:1), `medium`, `low`.
- `use`: `horticulture`, `garden_centre`, `hobby` (garden greenhouse at a house), `research`, `other`, `na` (for `not`).
- `note`: a few words; required for `unsure`, `low`, and anything unusual.

## output

One JSON object per line, per case, in the sheet's panel order:
`{"case": "k0001", "label": "glass", "frac": 1.0, "conf": "high", "use": "horticulture", "note": ""}`
