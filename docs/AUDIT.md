# Label audit (model vs label disagreements)

Each sheet `data/audit/a1/sheet_NNN.jpg` has up to 4 items (rows). Per row, left to right:
1. photo (48 m crop, 2026 orthophoto, 16 cm/px)
2. photo with the disputed blob outlined in yellow
3. photo with undisputed greenhouse tinted magenta (context) and the blob outlined in yellow
4. AHN height above ground (black 0 m, white >= 8 m; AHN is from 2020-2024 so new buildings can be missing).
   Glass greenhouses show a speckled pattern (laser hits the frame / passes the glass); flat ground is black.

The header gives the item number and the blob area. Two sources disagree about the yellow blob; you are not told
which says what. Decide whether the area inside the yellow outline is (mostly, > 50 %) greenhouse, using the rules
in docs/WINDOWS.md (walk-in greenhouses incl. foil tunnels and attached greenhouse sections; not: grass/paths
between tunnels, ditches, trees, shadows, sheds/halls, PV roofs, field covers, bare frames, hobby greenhouses):
- `greenhouse`, `not`, or `ambiguous` (say why)

Output: one JSON line per item: `{"item": 12, "decision": "not", "note": "grass gap between tunnels"}`
