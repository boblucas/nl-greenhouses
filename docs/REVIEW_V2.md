# Consensus review v2: is the outlined object a greenhouse?

Purpose: an inventory of **walk-in greenhouses relevant for energy use** (horticulture, garden centres, research).
Each item is one image with four panels (outline in yellow with a black halo):

| panel | what it is for |
|---|---|
| top-left: 2026 context (>= 60 m) | what the object is part of, neighbours, use of the site |
| top-right: 2026 detail at full 8 cm (36 m around a point inside the object) | roof material: glazing bars, panes, plants visible through glass, foil wrinkles, skylights, PV cells |
| bottom-left: 2025, same area | new or demolished since 2025; whitewash / screens that change between years |
| bottom-right: AHN height (black 0 m, white >= 8 m; flown 2020-2024) | glass greenhouses look **speckled / partly empty** (the laser passes the glass, hits frame and crop); halls look **solid and uniform**; fields, water, low covers look **flat black**. If 2025/2026 show a building where AHN is flat, the building is newer than AHN: ignore AHN. |

Judge only the area inside the yellow outline (> 50 % of it).

## Decisions

`greenhouse` (>= 80 % of the outline is greenhouse), `partial` (a greenhouse is there but the outline clearly
includes other things or covers only part; give `share`), `not` (< 20 % greenhouse; say what it is), `ambiguous`
(only after applying all rules below; say which rule could not be applied).

## Rules for the cases that caused disagreement

1. **Smooth white / milky roofs** (no glazing bars visible): greenhouse if the 8 cm detail shows translucency
   (crop rows, benches, pipes, light through the roof) or foil wrinkles / arch ribs, or if AHN is speckled;
   **hall** (not) if AHN is solid and uniform at roof height, or the roof has skylight strips, vents / fans,
   rooftop units, PV, sheet-metal seams or gutters with downpipes of a hall.
2. **Walk-in foil tunnel vs low tunnel / crop cover**: walk-in (greenhouse) if the span is >= 4 m wide, or there are
   doors / paths / people / vehicles inside, or a clear shadow (height >= 2 m). Spans < 2.5 m in field rows,
   fleece or foil lying on the crop, rain covers over orchards or strawberries, shade / insect netting: not.
3. **Derelict / disused glasshouse: not** (Bob 2026-11-16: they don't count - no energy use). Signs: broken or
   missing panes over parts of the roof, holes, collapsed sections, weeds / shrubs / trees inside or through the
   roof, no crop or benches visible, overgrown surroundings, a site being demolished. A greenhouse in use with a
   few broken panes stays greenhouse; when in doubt, compare 2025 and 2026 and the state of the site.
4. **Under construction**: frame without covering: not; covered (glass or foil on): greenhouse.
5. **PV**: rows of dark PV modules on the ground or covering a roof: not. A glass greenhouse with PV on part of
   the roof: greenhouse if glazing is visible on at least half of the outlined roof.
6. **Small greenhouses at houses** (< ~50 m2 in a residential garden, conservatories, glass extensions, pool
   houses, glass atria, carports / canopies): not. Allotment greenhouses: not. Commercial / estate glasshouses
   (kitchen gardens of estates, nurseries) of any size: greenhouse.
7. **Garden centres**: glass or foil sales halls with a translucent roof: greenhouse. Opaque shop halls and open
   canopies over outdoor sales areas: not.
8. **Dark roofs**: blackout screens (dark but with glazing bars / gutters at greenhouse spacing, often next to
   light greenhouse sections, AHN speckled): greenhouse. Container fields on black ground cloth (flat in AHN, no
   roof structure): not.
9. **Water, roads, yards, fields, trailers, tents, silage clamps, ships**: not.
10. **Blank / missing photo**: ambiguous, note "blank".

## Output

One JSON line per item: `{"item": 7, "decision": "greenhouse", "share": 1.0, "rule": 1, "note": "..."}`
(`rule`: the number of the rule you used, or 0 if none applied).
