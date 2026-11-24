"""Collect the build-year judgements (docs/BUILDYEAR.md; Sonnet agents on timeline sheets) per greenhouse object.

python tools/buildyear_merge.py -> data/product/build_year.parquet (one row per oid)
Sources: pilot y1 (Sonnet, labels/audit/y1_sonnet*.jsonl) and national run y2 (labels/audit/y2_sonnet_b*.jsonl).
Columns: by_first_seen (first panel year showing the current greenhouse: photo year, or the AHN year for '<=YYYY'),
by_older (True when first_year was '<=YYYY': standing in the earliest panel showing it, possibly older),
by_last_absent (latest panel year without it; build year in (by_last_absent, by_first_seen]), by_source (photo / ahn),
by_construction_year, by_before, by_confidence, by_note, by_round; by_flag_not_gh = the note says the object is not a
horticultural greenhouse (pool hall, atrium, basin, industrial hall ...): candidates for review, not removed.
"""
import glob

import pandas as pd

rows = []
for rnd, pat in [('y1', 'labels/audit/y1_sonnet*.jsonl'), ('y2', 'labels/audit/y2_sonnet_b*.jsonl')]:
    fs = sorted(glob.glob(pat))
    if not fs:
        continue
    v = pd.concat([pd.read_json(f, lines=True) for f in fs]).drop_duplicates('item', keep='last')
    it = pd.read_parquet(f'data/audit/{rnd}/items.parquet', columns=['item', 'oid'])
    rows.append(it.merge(v, on='item').assign(by_round=rnd))
d = pd.concat(rows, ignore_index=True)
fy = d.first_year.astype(str).str.strip()
d['by_older'] = fy.str.startswith('<=')
d['by_first_seen'] = pd.to_numeric(fy.str.replace('<=', '').str[:4], errors='coerce').astype('Int64')
d['by_last_absent'] = pd.to_numeric(d.last_absent, errors='coerce').astype('Int64')
d['by_construction_year'] = pd.to_numeric(d.construction_year, errors='coerce').astype('Int64')
d = d.rename(columns={'first_year_source': 'by_source', 'before': 'by_before', 'confidence': 'by_confidence', 'note': 'by_note'})
NOT_GH = (r'not a (?:real |horticultural |glass )?greenhouse|not horticult|pool hall|swimming|atrium|leisure|holiday|'
          r'zwembad|water basin|not a glasshouse|non-greenhouse|flat[- ]roof(?:ed)? (?:building|hall)')
d['by_flag_not_gh'] = d.by_note.fillna('').str.contains(NOT_GH, case=False, regex=True)   # note suggests: review
out = d[['oid', 'by_first_seen', 'by_older', 'by_last_absent', 'by_source', 'by_construction_year', 'by_before',
         'by_confidence', 'by_note', 'by_flag_not_gh', 'by_round']].drop_duplicates('oid', keep='last')
out.to_parquet('data/product/build_year.parquet')
print(len(out), 'objects; older-than-panel share', round(out.by_older.mean(), 3), '; first seen by decade:',
      (out.by_first_seen // 10 * 10).value_counts().sort_index().to_dict(), '; unparsed', int(out.by_first_seen.isna().sum()))
