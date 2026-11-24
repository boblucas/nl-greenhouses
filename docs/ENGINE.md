# Engine / boiler house signs at buffer-tank sites (audit en1)

Sheets: `data/audit/en1/item_NNNNN.jpg` (tools/engine_sheets.py), one per site = confirmed heat buffer tanks within 60 m.

| panel | content |
|---|---|
| top left | 2026 photo, 100-200 m around the site; buffer tanks yellow; cyan box = detail |
| top right | 2026 8 cm detail, 40 m: the building nearest to the tanks that is neither tank nor greenhouse |
| bottom left | 2025 photo, same area as top left (plume / changes) |
| bottom right | height above ground 0-25 m from the newest AHN (source in the caption) |

The photos are not true orthophotos: tall objects lean away from the image centre, so tank tops and stacks
appear shifted from their base. Exhaust stacks are thin (0.5-1.5 m) and are mostly visible by their long
**shadow** or a **plume** (white steam). The AHN does not resolve them.

## What to record (one JSON line per item)

```json
{"item": 12, "engine_house": "yes", "n_stacks": 2, "plume": "2025", "cooler_banks": 1, "cooler_fans": 12,
 "gas_station": "unclear", "co2_tank": "no", "biomass": "no", "confidence": "high", "note": "..."}
```

| field | values | meaning |
|---|---|---|
| engine_house | yes / no / unclear | a building that houses a CHP gas engine or boiler: hall next to the tanks with stacks, roof coolers, ventilation hoods, pipe bridge to the tanks |
| n_stacks | int | exhaust stacks / chimneys visible within the site (count shadows, plume sources, roof pipes clearly taller than the roof). 0 if none |
| plume | none / 2025 / 2026 / both | visible exhaust or steam plume |
| cooler_banks | int | banks of dry coolers / emergency coolers (rows of round fans in a frame), on roofs or on the ground. 0 if none |
| cooler_fans | int | approximate total fan count over all banks (round fan discs). 0 if none |
| gas_station | yes / no / unclear | gas receiving / metering station: small fenced compound or kiosk, often by the road, with yellow pipes / cabinets. Expect mostly unclear |
| co2_tank | yes / no / unclear | upright slim white liquid-CO2 tank (2-4 m across) with a small evaporator unit |
| biomass | yes / no / unclear | wood-chip bunkers / moving-floor storage / chip heaps next to a boiler hall |
| confidence | high / medium / low | |
| note | short text | anything relevant (e.g. "two sites in view", "engine house outside detail, see top left") |

Look at all four panels. Count only things belonging to the yellow tanks' site; if two businesses are in view
say so in the note. Do not count greenhouse roof vents or screen motors as coolers.
