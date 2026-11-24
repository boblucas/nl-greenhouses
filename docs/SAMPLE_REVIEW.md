# Sample review (is the outlined object a greenhouse?)

Each sheet `data/audit/<round>/sheet_NNN.jpg` has up to 4 items (rows). Per row: photo (2026, crop size in the
header) | photo with the object outlined in yellow | AHN height above ground (black 0 m, white >= 8 m; AHN is
2020-2024, so recent buildings can be missing; glass greenhouses look speckled).

You are not told where the outline comes from. Judge the area inside the yellow outline with the rules of
docs/WINDOWS.md (walk-in greenhouse incl. foil tunnels, whitewashed / screened glass, attached greenhouse sections,
garden-centre glass halls; NOT: halls / sheds / houses, PV or skylight roofs, field covers and foil ridges, bare
frames, demolished sites, tents, water, hobby greenhouses at houses).

Output one JSON line per item:
`{"item": 7, "decision": "greenhouse" | "not" | "partial" | "ambiguous", "share": 0.0-1.0, "note": "..."}`
- `greenhouse`: >= 80 % of the outlined area is greenhouse
- `partial`: a greenhouse is there but the outline is clearly too big / too small / includes other buildings;
  `share` = fraction of the outlined area that is greenhouse
- `not`: < 20 % greenhouse (say what it is in `note`)
- `ambiguous`: cannot tell (say why)
