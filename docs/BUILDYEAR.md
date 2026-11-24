# Build year from the 2016-2026 orthophoto record (audit y1, ...)

Sheets: `data/audit/<round>/item_NNNNN.jpg` (tools/year_strips.py). One greenhouse object per sheet: the same square
crop in every PDOK orthophoto year 2016-2026 (2016-2020 at 25 cm, 2021-2026 at ~8 cm, all shown at the same size).
The **2026** panel has the object's outline in yellow: that is the greenhouse whose build year we want.

**Height panels (blue captions)** are inserted in the timeline at their flight date: AHN1 (flown 1996-2002, exact year unknown;
sparse points, so roofs look blotchy / striped - a block pattern filling the outline still means a building), AHN2 (flown ~2007-2012), AHN3
(~2014-2019), AHN4 (~2020-2022) and the newest AHN5/AHN6 (2023-2026). AHN is the national airborne laser scan: each
panel shows height above ground at 0.5 m, black = ground, white = 10 m or more, with the 2026 outline in yellow. A
greenhouse is a uniform grey block (typically 4-8 m) filling the outline, often with a faint ridge/gutter line pattern;
glass sometimes gives speckled / missing returns (black dots) - still a greenhouse if the block shape is there. A field
is black; trees are irregular bright blobs; a different building has a different footprint or height.
How to use them:
- Before 2016 only the AHN panels exist: if AHN1, AHN2 and/or AHN3 show a block matching the outline, the greenhouse (or one
  with the same footprint) stood then -> first_year "<=YYYY" with YYYY the earliest AHN year that shows it.
- Compare AHN with AHN first (same sensor): a change in block height or footprint between epochs indicates a rebuild.
  Comparing AHN with a photo is less reliable (different sensor and resolution).
- The AHN date is approximate (within about a year; AHN1 only 1996-2002). An empty AHN1 panel is weaker evidence of
  absence than an empty AHN2-6 panel (AHN1 point density is low and varies by region).

Photos are taken in spring; a greenhouse built in year Y usually first shows complete in the photo of Y+1, and often as
construction (steel frame, foundations, bare levelled ground) in the photo of Y.

## What to record (one JSON line per item)

```json
{"item": 7, "first_year": 2019, "first_year_source": "photo", "last_absent": 2018, "construction_year": 2018, "before": "other_greenhouse", "confidence": "high", "note": "..."}
```

| field | values | meaning |
|---|---|---|
| first_year | 2016 ... 2026, or "<=YYYY" | first photo year in which the **current** greenhouse (same footprint, same roof layout) is visible complete. If it already stands in the 2016 photo and does not change: "<=YYYY" with YYYY the year of the earliest AHN panel showing the same block (e.g. "<=2010"; use "<=2002" for AHN1), or "<=2016" if no AHN panel shows it before 2016 |
| first_year_source | photo / ahn | which kind of panel gave first_year |
| last_absent | year or null | the latest panel year (photo or AHN) in which the current greenhouse clearly was **not** there (field, other building, older greenhouse, construction). null if it is in every panel. Build year lies in (last_absent, first_year] |
| construction_year | year or null | photo year showing construction of the current greenhouse (frame, foundation, bare levelled plot right before it appears); null if not seen |
| before | none / field / other_greenhouse / building / unclear | what occupied the footprint before the current greenhouse (none if it is older than every panel) |
| confidence | high / medium / low | |
| note | short text | e.g. "partly rebuilt: north half new in 2021", "roof whitewash changes only" |

Rules
- Roof whitewash, screens, colour changes between years and different photo resolution are **not** a new greenhouse.
- A replaced greenhouse (old one demolished, new one built on the same spot) counts as new: first_year = year the new one appears.
- If only part of the outlined footprint is new, give first_year for the larger part and describe it in the note.
