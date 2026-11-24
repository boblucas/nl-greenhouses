"""National glass-greenhouse product with all per-object metadata and labels, plus file-level provenance.

python tools/build_product.py [--min 500]
In: data/product/nl_v4_detections.parquet, nl_v4_scores.parquet; agent votes labels/audit/{n1,p4}_*.jsonl on
    data/audit/{n1,p4}/items.parquet; data/sources/gemeenten_2026.parquet (PDOK); BAG pand (bag-light.gpkg);
    $KASSEN_WORK/ortho2026_16/wms_tiles.txt (tiles built from PDOK WMS instead of the original files).
Out: data/product/nl_glass_greenhouses_2026.parquet (+ .csv without geometry) - one row per detected object >= MIN m2.
Target (Bob 2026-11-16): glass_in_use = glass greenhouse, covered, not removed, inside not weeds / junk_storage.
Decision: agents (3 blind votes, majority) where reviewed (band [0.25, 0.95) for >= 1000 m2 and the random audit p4),
otherwise model (p >= 0.5). Garden centres (OSM), mixed areas and non-horticultural glass (reviews ngh*) get a status, glass_in_use stays as decided.
"""
import glob
import json
import subprocess
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import os
from kassen.paths import WORK  # noqa: E402
from kassen.store import write_parts  # noqa: E402

MIN = float(sys.argv[sys.argv.index('--min') + 1]) if '--min' in sys.argv else 500.0
det = gpd.read_parquet('data/product/nl_v4_detections.parquet')
sc = pd.read_parquet('data/product/nl_v4_scores.parquet').set_index('oid')
d = det[det.area_m2 >= MIN].copy()
d = d.join(sc[['p', 'p_min', 'p_max']], how='left').rename(columns={'p_mean': 'p_detector', 'p': 'p_classifier'})
d['size_class'] = np.where(d.area_m2 >= 1000, '>=1000', '500-1000')
if Path('data/product/heights.parquet').exists():          # AHN height metrics (tools/heights.py)
    d = d.join(pd.read_parquet('data/product/heights.parquet').set_index('oid'), how='left')
d['glass_in_use_model'] = d.p_classifier >= 0.5


def votes(round_):
    if not glob.glob(f'labels/audit/{round_}_*_part*.jsonl'):
        return pd.DataFrame()
    it = gpd.read_parquet(f'data/audit/{round_}/items.parquet').set_index('item')
    v = pd.concat([pd.read_json(f, lines=True).assign(ps=Path(f).stem.split('_')[1])
                   for f in sorted(glob.glob(f'labels/audit/{round_}_*_part*.jsonl'))]).drop_duplicates(['item', 'ps'], keep='last')
    v['clean'] = v.clean.fillna(False).astype(bool)
    v['y'] = (v.clean & v['class'].eq('glass_greenhouse') & v.covered.eq(1) & v.changed.ne('removed')
              & ~v.inside.isin(['weeds', 'junk_storage'])).astype(int)
    mode = lambda s: s.dropna().mode().iloc[0] if s.notna().any() else None   # noqa: E731
    c = v[v.clean]
    g = v.groupby('item')
    out = pd.DataFrame({'n_votes': g.size(), 'votes_glass_in_use': g.y.sum(), 'votes_clean': g.clean.sum(),
                        'notes': g.note.agg(lambda s: ' | '.join(map(str, s)))})
    for f in ['class', 'covered', 'broken', 'roof', 'inside', 'changed']:
        out['agent_' + f] = c.groupby('item')[f].agg(mode)
    out['oid'] = pd.to_numeric(pd.Series(it.oid.reindex(out.index).values, index=out.index), errors='coerce')  # pv1 ids are str
    out = out[out.oid.notna()].assign(oid=lambda x: x.oid.astype(int))   # (split-part ids like '123_0' are not detections)
    out['review'] = round_
    return out.set_index('oid')


pv1 = votes('pv1')
pv3 = pv1[pv1.n_votes == 3] if len(pv1) else pv1     # confirmed (3 votes) under the newer PV-roof rule: first priority
pv_rest = pv1[pv1.n_votes < 3] if len(pv1) else pv1   # single screening votes: only where nothing else exists
rv = pd.concat([x for x in (pv3, votes('n1'), votes('p4'), pv_rest) if len(x)])
rv = rv[~rv.index.duplicated(keep='first')]
d = d.join(rv, how='left')
rev = d.n_votes.notna()
d['glass_in_use'] = d.glass_in_use_model
d.loc[rev, 'glass_in_use'] = d.loc[rev, 'votes_glass_in_use'] * 2 > d.loc[rev, 'n_votes']
d['decided_by'] = np.where(rev, 'agents', 'model')
d['pv_roof'] = rev & d.agent_roof.eq('pv')         # greenhouse with PV on the roof (counts, Bob 2026-11-18)
d['status'] = np.where(d.garden_centre, 'garden_centre', np.where(rev & (d.votes_clean * 2 < d.n_votes), 'mixed', 'ok'))
# location
rp = d.representative_point()
d['tile_x'], d['tile_y'] = (rp.x // 1000 * 1000).astype(int), (rp.y // 1000 * 1000).astype(int)
ll = gpd.GeoSeries(rp, crs=28992).to_crs(4326)
d['lon'], d['lat'] = ll.x.round(6), ll.y.round(6)
gm = gpd.read_parquet('data/sources/gemeenten_2026.parquet').to_crs(28992)
j = gpd.sjoin(gpd.GeoDataFrame(geometry=rp, crs=28992), gm[['identificatie', 'naam', 'geometry']], predicate='within')
j = j[~j.index.duplicated()]
d['gemeente_code'], d['gemeente'] = j.identificatie.reindex(d.index).values, j.naam.reindex(d.index).values
outside = d.gemeente.isna()      # 1 km photo tiles extend into BE / DE: drop objects whose point is in no Dutch municipality
print(f'dropped {int(outside.sum())} objects outside NL ({d[outside].area_m2.sum() / 1e4:.0f} ha)')
d, rp = d[~outside], rp[~outside]
wms = {tuple(map(int, l.split()[0].split('_'))) for l in open(str(WORK / 'ortho2026_16/wms_tiles.txt')) if ' wms ' in l}
d['imagery_16cm'] = ['pdok_wms' if (x, y) in wms else 'original_8cm_averaged' for x, y in zip(d.tile_x, d.tile_y)]
# BAG panden overlapping the object (>= 10 m2) + rooftop PV area on them (nl-rooftop-pv 2026)
pand = gpd.read_file(str(WORK / 'sources/bag-light.gpkg'), layer='pand', columns=['identificatie', 'bouwjaar'],
                     bbox=tuple(d.total_bounds), engine='pyogrio')
pand = pand.iloc[gpd.sjoin(pand[['geometry']], d[['geometry']], predicate='intersects').index.unique()]
jb = gpd.overlay(pand[['identificatie', 'bouwjaar', 'geometry']], d.reset_index()[['index', 'geometry']], keep_geom_type=True)
jb = jb[jb.area >= 10]
d['bag_n'] = jb.groupby('index').size().reindex(d.index).fillna(0).astype(int)
d['bag_ids'] = jb.groupby('index').identificatie.agg(' '.join).reindex(d.index).fillna('')
d['bag_bouwjaar_min'] = jb.groupby('index').bouwjaar.min().reindex(d.index)
pvb = pd.read_parquet(os.environ.get('KASSEN_PV_BUILDINGS', WORK / 'sources' / 'pv_buildings.parquet'), columns=['pand_id', 'pv_area_m2'])
pvb = dict(zip(pvb.pand_id.astype(str).str.zfill(16), pvb.pv_area_m2.fillna(0)))
d['pv_share'] = [round(min(1.5, sum(pvb.get(i, 0) for i in s.split()) / a), 3) if s else 0.0 for s, a in zip(d.bag_ids, d.area_m2)]
d = d.reset_index().rename(columns={'index': 'oid'})
d['oid'] = d.oid.astype(str)
d['parent_oid'] = None
# split mixed objects into clean parts (docs/SPLIT.md, labels/audit/split1_part*.jsonl on data/audit/split1/<oid>/seg.npz)
import rasterio.features  # noqa: E402
from rasterio.transform import from_bounds  # noqa: E402
from shapely.geometry import shape  # noqa: E402
from shapely.ops import unary_union  # noqa: E402
sp = [json.loads(l) for f in sorted(glob.glob('labels/audit/split1_part*.jsonl')) for l in open(f) if l.strip()]
rows, done = [], set()
for rec in {r['oid']: r for r in sp}.values():
    par = d[d.oid == str(rec['oid'])]
    if not len(par):
        continue
    z = np.load(f"data/audit/split1/{rec['oid']}/seg.npz")
    seg, bnd = z['seg'], z['bounds']
    n = seg.shape[0]
    tr = from_bounds(*bnd, n, n)
    listed = {i for pt in rec['parts'] if pt['ids'] != 'rest' for i in pt['ids']}
    for k, pt in enumerate(rec['parts']):
        ids = [i for i in range(1, seg.max() + 1) if i not in listed] if pt['ids'] == 'rest' else pt['ids']
        m = np.isin(seg, ids)
        if not m.any():
            continue
        geom = unary_union([shape(g) for g, v in rasterio.features.shapes(m.astype(np.uint8), mask=m, transform=tr) if v == 1])
        geom = geom.intersection(par.geometry.iloc[0])
        if geom.is_empty:
            continue
        row = par.iloc[0].to_dict()
        y = (pt.get('class') == 'glass_greenhouse' and pt.get('covered') is True and pt.get('changed') != 'removed'
             and pt.get('inside') not in ('weeds', 'junk_storage'))
        row.update(oid=f"{rec['oid']}_{k}", parent_oid=str(rec['oid']), geometry=geom, area_m2=geom.area, glass_in_use=y,
                   decided_by='agents_split', status='ok', agent_class=pt.get('class'), agent_covered=pt.get('covered'),
                   agent_broken=pt.get('broken'), agent_roof=pt.get('roof'), agent_inside=pt.get('inside'),
                   agent_changed=pt.get('changed'), notes=pt.get('note', ''), pv_roof=pt.get('roof') == 'pv',
                   size_class='>=1000' if geom.area >= 1000 else ('500-1000' if geom.area >= 500 else '<500'))
        rows.append(row)
    done.add(str(rec['oid']))
if rows:
    d = pd.concat([d[~d.oid.isin(done)], pd.DataFrame(rows)], ignore_index=True)
    d = gpd.GeoDataFrame(d, geometry='geometry', crs=28992)
print(f'split {len(done)} mixed objects into {len(rows)} parts')
ng = sorted(glob.glob('labels/audit/ngh*_opus.jsonl'))    # reviews: ngh1 = build-year note said 'not a greenhouse', ngh2 = h50 > 8 m
if ng:
    v = pd.concat([pd.read_json(f, lines=True) for f in ng]).astype({'oid': str}).drop_duplicates('oid', keep='last')
    nog, nhg = d.oid.isin(v.oid[v.kind.eq('not_glass')]), d.oid.isin(v.oid[v.kind.eq('non_horticultural_glass')])
    d.loc[nog, 'glass_in_use'], d.loc[nog, 'decided_by'] = False, 'agents_ngh'
    d.loc[nhg, 'status'] = 'non_horticultural'               # glass, but pool hall / atrium / shop: like garden centres
    print(f'ngh reviews: {int(nog.sum())} not glass -> not in use; {int(nhg.sum())} non-horticultural glass -> status')
cols = ['oid', 'parent_oid', 'area_m2', 'size_class', 'glass_in_use', 'decided_by', 'status', 'glass_in_use_model', 'p_classifier', 'p_min',
        'p_max', 'p_detector', 'review', 'n_votes', 'votes_glass_in_use', 'votes_clean', 'agent_class', 'agent_covered',
        'agent_broken', 'agent_roof', 'agent_inside', 'agent_changed', 'notes', 'pv_roof', 'pv_share', 'ahn_share_gt2m', 'ahn_h50_gt2m', 'ahn_h90', 'ahn_h99', 'ahn_newer', 'ahn_source', 'province', 'gemeente', 'gemeente_code',
        'lat', 'lon', 'tile_x', 'tile_y', 'imagery_16cm', 'in_register', 'garden_centre', 'bag_n', 'bag_ids',
        'bag_bouwjaar_min', 'geometry']
tk = Path('data/product/buffer_tanks.parquet')               # heat buffer tanks (tools/tanks.py), nearest greenhouse <= 150 m
if tk.exists():
    t = gpd.read_parquet(tk).reset_index(drop=True)
    if 'confirmed_buffer' in t:                                 # agent-reviewed (tools/tank_confirm.py)
        t = t[t.confirmed_buffer]
    elif 'likely_buffer' in t:                                  # decision model p_tank >= 0.5 (tools/tank_model.py)
        t = t[t.likely_buffer]
    t['tank_id'] = 'T' + t.index.astype(str)
    t['diam_s'] = t.diameter_m.round(1).astype(str)
    t['signs'] = t.engine_signs.fillna('') if 'engine_signs' in t else ''
    agg = t.groupby('greenhouse_oid').agg(n_tanks=('tank_id', 'size'), tank_volume_m3=('volume_m3', 'sum'),
                                          tank_diameters_m=('diam_s', ' '.join), tank_ids=('tank_id', ' '.join),
                                          engine_signs=('signs', lambda s: ' | '.join(x for x in s if x)))
    d = d.join(agg, on='oid')
    d['n_tanks'] = d.n_tanks.fillna(0).astype(int)
    cols = cols[:-1] + ['n_tanks', 'tank_volume_m3', 'tank_diameters_m', 'tank_ids', 'engine_signs', 'geometry']
    if 'en_site' in t:                                          # engine-house audit en1 (tools/engine_merge.py), per site
        s = t.dropna(subset=['en_site']).drop_duplicates(['greenhouse_oid', 'en_site'])
        yes = lambda c: s[c].eq('yes')  # noqa: E731
        s = s.assign(eh=s.en_engine_house.map({'yes': 2, 'unclear': 1, 'no': 0}), pl=~s.en_plume.isin(['none', None]),
                     gs=yes('en_gas_station'), co=yes('en_co2_tank'), bi=yes('en_biomass'))
        e = s.groupby('greenhouse_oid').agg(engine_house=('eh', 'max'), n_stacks=('en_n_stacks', 'sum'),
                                            cooler_fans=('en_cooler_fans', 'sum'), plume=('pl', 'any'),
                                            gas_station=('gs', 'any'), co2_tank=('co', 'any'), biomass=('bi', 'any'))
        e['engine_house'] = e.engine_house.map({2: 'yes', 1: 'unclear', 0: 'no'})
        d = d.join(e, on='oid')
        cols = cols[:-1] + list(e.columns) + ['geometry']
by = Path('data/product/build_year.parquet')                # build year from the photo + AHN timeline (tools/buildyear_merge.py)
if by.exists():
    b = pd.read_parquet(by)
    d = d.merge(b, on='oid', how='left')
    cols = cols[:-1] + [c for c in b.columns if c != 'oid'] + ['geometry']
d = gpd.GeoDataFrame(d[cols], crs=28992)
commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
acc = json.load(open('data/product/accuracy.json')) if Path('data/product/accuracy.json').exists() else {}
meta = {'title': 'Glass greenhouses in use, the Netherlands, 2026 (objects >= %d m2)' % MIN,
        'created': pd.Timestamp.now().isoformat(timespec='seconds'), 'git_commit': commit, 'crs': 'EPSG:28992',
        'imagery': 'PDOK Beeldmateriaal 2026 orthophoto (8/5 cm originals; detection on 16 cm: averaged originals or PDOK WMS '
                   '2026_orthoHR, see column imagery_16cm); 2025 orthoHR and AHN (dsm/dtm 0.5 m) for review sheets',
        'detector': 'UNet convnext_base 16 cm, runs/v4/best.pt; polygons >= 20 m2, merged across 1 km tiles',
        'classifier': 'two-view convnext_tiny tree classifier runs/objcls_v7 (3 seeds), target = glass greenhouse in use',
        'target': 'glass greenhouse, covered, not removed since 2025, inside not weeds / junk_storage (derelict and storage '
                  'glasshouses do not count); garden centres flagged via OSM shop=garden_centre; labels docs/LABELS_V3.md',
        'decision': 'agents (3 blind votes, majority) for reviewed objects (classifier score in [0.25, 0.95) for >= 1000 m2, '
                    'plus random audit sample p4), else classifier p >= 0.5; 500-1000 m2: classifier only except audit',
        'registers': 'TOP10NL kas/warenhuis + OSM building=greenhouse (in_register), BAG pand (bag_*), PDOK gemeenten 2026',
        'tanks': 'heat buffer tanks within 150 m (tools/tanks.py on newest AHN6/AHN5, shape model tools/tank_model.py, every '
                 'likely tank agent-reviewed tk1-3, tools/tank_confirm.py); n_tanks, tank_volume_m3 (cylinder from AHN '
                 'diameter x height), tank_diameters_m, tank_ids (rows of buffer_tanks.parquet), engine_signs (agent text); '
                 'tanks built after the AHN flight are missed; engine_house / n_stacks / cooler_fans / plume / gas_station / '
                 'co2_tank / biomass: one Opus agent judgement per tank site from 2025+2026 photos (audit en1, docs/ENGINE.md), '
                 'summed over sites (a site shared by two greenhouse objects counts at both); stack and fan counts approximate, gas_station mostly unclear',
        'build_year': 'by_*: first timeline panel showing the current greenhouse (photos 2016-2026; AHN1 1996-2002, AHN2 '
                      '~2007-2013, AHN3 ~2014-2019, AHN4, AHN5/6); by_older = already in the earliest panel showing it '
                      '(build year <= by_first_seen); build year in (by_last_absent, by_first_seen]; one Sonnet agent '
                      'judgement per glass-in-use object (docs/BUILDYEAR.md; pilot y1: Sonnet vs Opus identical 0.93, same '
                      'pre/post-2016 class 0.99); rebuilds count as new; compare bag_bouwjaar_min (BAG keeps the original year)',
        'accuracy': json.dumps(acc)}
out = Path('data/product/nl_glass_greenhouses_2026.parquet')   # directory of parts < 90 MB (kassen.store)
write_parts(d, out, meta={f'kassen:{k}'.encode(): str(v).encode() for k, v in meta.items()})
d.drop(columns='geometry').to_csv(out.with_suffix('.csv'), index=False)
ok = d[(d.status == 'ok') & d.glass_in_use]
print(f'{len(d):,} objects >= {MIN:.0f} m2; glass in use (status ok): {len(ok):,} / {ok.area_m2.sum() / 1e4:,.0f} ha '
      f'(>= 1000: {(ok.size_class == ">=1000").sum():,} / {ok[ok.size_class == ">=1000"].area_m2.sum() / 1e4:,.0f} ha); '
      f'decided by agents {int((d.decided_by == "agents").sum())}; mixed {int((d.status == "mixed").sum())}; '
      f'garden centres {int(d.garden_centre.sum())}; no gemeente {int(d.gemeente.isna().sum())}')
