# Splitting mixed objects into clean parts

Some detected objects mix things or states (glass + foil, glazed + bare frame, greenhouse + hall, a storage section
inside a glasshouse, a part built since 2025). They must be split into **clean parts**: each part is ONE thing in
ONE state (docs/LABELS_V3.md, "clean"). You assign the object's superpixels to parts and label every part.

Per object, in `data/audit/split1/<oid>/`:
- `plain.jpg`: 2026 photo around the object (yellow outline = the object). Look at this first.
- `ids.jpg`: the same with the object cut into numbered superpixels (cyan borders). Every number belongs to exactly one part.
- `info.json`: area, number of superpixels, and `earlier_votes`: three earlier reviewers' descriptions of the parts with
  rough shares and locations (they looked at 8 cm detail, 2025 and AHN). Use them as a guide; the photo decides.

Zoom into a region with a crop when parts are hard to see (project .venv python + PIL, files in the scratchpad).

## Output: one JSON line per object
`{"oid": 10483, "parts": [{"ids": [1, 2, 3], "class": "plastic_greenhouse", "covered": true, "broken": false,
"roof": "diffuse", "inside": "not_visible", "changed": "same", "note": "..."}, {"ids": "rest", "class": ..., ...}],
"confidence": "high|medium|low", "note": "..."}`

- Every id from 1 to n_superpixels in exactly one part; one part may use `"ids": "rest"` for all ids not listed elsewhere.
- Part fields follow LABELS_V3 (class, covered, broken, roof, inside, changed; null where they do not apply). Each part
  must itself be clean. A superpixel that straddles two parts goes to the part covering most of it.
- Use as few parts as the object needs (usually 2-3). If the object turns out to be clean after all, give one part with
  `"ids": "rest"` and say so in the note.
