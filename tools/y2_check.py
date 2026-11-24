"""Check that build-year labels were made from the sheet: the note must start with the AHN2 flight month from the
sheet caption (data/audit/<round>/ahn/dates.json); a correct month is only knowable from the image.

python tools/y2_check.py labels/audit/y2_sonnet_b40.jsonl [...]
"""
import json
import re
import sys

D = json.load(open('data/audit/y2/ahn/dates.json'))['item']
for f in sys.argv[1:]:
    L = [json.loads(x) for x in open(f)]
    hit = tot = 0
    for x in L:
        m = re.search(r'AHN2[^0-9]{0,8}(20\d\d-\d\d)', str(x.get('note', '')))
        if m:
            tot += 1
            hit += any(d[:7] == m[1] for d in D.get(str(x['item']), {}).get('AHN2', []))
    print(f'{f}: {len(L)} labels, {len({x["item"] for x in L})} unique; AHN2 month stated {tot}, correct {hit}')
