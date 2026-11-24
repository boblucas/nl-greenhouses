"""Adjudication app: Bob decides the objects the agent reviewers disagreed on (blind; votes shown after answering).

python -m kassen.adjudicate data/audit/c1_disputed.csv labels/audit/c1_bob.csv [port, default 8812]
csv: item, votes (e.g. "greenhouse,not,greenhouse"), notes; images data/audit/c1/item_NNNNN.jpg.
Keys: g greenhouse, p partial, n not, a ambiguous; space next; b back. Answers appended to the output csv (last answer wins).
Comment box: free-text observation per item (ctrl+enter saves; a label is optional), appended to <out>_comments.csv.
"""
import csv
import os
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
IMG = ROOT / os.environ.get('KASSEN_IMG', 'data/audit/c1')            # sheets dir (national: data/audit/n1)
KEYS = dict(g='greenhouse', p='partial', n='not', a='ambiguous')
PAGE = """<!doctype html><meta charset=utf-8><title>kassen adjudication</title>
<style>body{font:15px system-ui;margin:10px;background:#111;color:#ddd}img{max-height:72vh;max-width:96vw}
#res{font-size:17px;min-height:22px;margin:6px 0}.k{color:#fc0}</style>
<div id=hd></div><img id=im><div id=res></div>
<textarea id=cm rows=3 style="width:96vw;background:#222;color:#ddd;font:15px system-ui" placeholder="what do you see? (saved automatically; ctrl+enter saves and shows the agents' votes; esc leaves the box)"></textarea>
<div><button onclick="go(-1)">&#9664; back</button> <button onclick="go(1)">next &#9654;</button> <span id=cs style="color:#8c8"></span></div>
<div style="color:#888">keys (outside the box): g greenhouse, p partial, n not, a ambiguous &middot; space next &middot; b back</div>
<script>
let q=[],i=0,answered=false,timer=null;
const cm=document.getElementById('cm'), cs=document.getElementById('cs');
async function load(){q=await (await fetch('/queue')).json(); i=q.findIndex(c=>!c.done); if(i<0)i=q.length; show()}
function show(){answered=false; document.getElementById('res').innerHTML=''; cs.textContent='';
 cm.value=(q[i]&&q[i].comment)||'';
 if(i>=q.length){document.getElementById('hd').textContent='all done ('+q.length+')';return}
 const c=q[i]; document.getElementById('hd').innerHTML=`item <b>${c.item}</b> &middot; ${i+1}/${q.length} &middot; ${q.filter(x=>x.done).length} done &middot; <a style="color:#8cf" target=_blank href="https://www.google.com/maps/@?api=1&map_action=map&basemap=satellite&zoom=19&center=${c.lat},${c.lon}">google maps</a>`;
 document.getElementById('im').src='/img/'+c.item}
function reveal(you){const c=q[i]; answered=true;
 document.getElementById('res').innerHTML=(you?`you: <span class=k>${you}</span> &middot; `:'')+`agents: <span class=k>${c.votes}</span> &middot; ${c.notes||''} &middot; space / next`}
function save(beacon){clearTimeout(timer); if(i>=q.length)return; const c=q[i], t=cm.value.trim();
 if(t===(c.comment||''))return; c.comment=t; if(t)c.done=true;
 const body=JSON.stringify({item:c.item,comment:t});
 if(beacon&&navigator.sendBeacon){navigator.sendBeacon('/comment',body)}
 else{fetch('/comment',{method:'POST',body,keepalive:true}).then(r=>{cs.textContent=r.ok?'saved '+new Date().toLocaleTimeString():'SAVE FAILED - text kept in box'})
   .catch(()=>{cs.textContent='SAVE FAILED - text kept in box'})}}
cm.addEventListener('input',()=>{cs.textContent='typing...'; clearTimeout(timer); timer=setTimeout(()=>save(),1000)});
cm.addEventListener('blur',()=>save());
window.addEventListener('pagehide',()=>save(true));
window.addEventListener('beforeunload',()=>save(true));
function go(d){save(); const j=i+d; if(j<0||j>q.length)return; i=j; show()}
async function answer(l){if(i>=q.length)return; const c=q[i]; save();
 await fetch('/answer',{method:'POST',body:JSON.stringify({item:c.item,label:l})}); c.done=true; reveal(l)}
document.addEventListener('keydown',e=>{const K=%KEYS%;
 if(e.target===cm){if(e.key=='Enter'&&(e.ctrlKey||e.metaKey)){save(); cm.blur(); reveal(); e.preventDefault()} else if(e.key=='Escape'){cm.blur()} return}
 if(K[e.key]&&!answered){answer(K[e.key])} else if(e.key==' '||e.key=='Enter'){go(1);e.preventDefault()}
 else if(e.key=='b'){go(-1)}});
load()
</script>"""


class App(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, body, ctype='application/json'):
        b = body if isinstance(body, bytes) else body.encode()
        self.send_response(200)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        p = urlparse(self.path).path
        if p == '/':
            self.send(PAGE.replace('%KEYS%', json.dumps(KEYS)), 'text/html')
        elif p == '/queue':
            done = set(pd.read_csv(OUT).item) if OUT.exists() else set()
            cm = (pd.read_csv(CMT).drop_duplicates('item', keep='last').set_index('item').comment.to_dict()
                  if CMT.exists() else {})
            self.send(json.dumps([{**r, 'done': r['item'] in done or r['item'] in cm, 'comment': cm.get(r['item'], '')}
                                  for r in QUEUE]))
        elif p.startswith('/img/'):
            self.send((IMG / f'item_{int(p.split("/")[-1]):05d}.jpg').read_bytes(), 'image/jpeg')

    def do_POST(self):
        d = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        dst, head, row = ((CMT, ['item', 'comment', 'time'], [d['item'], d.get('comment', '')]) if self.path == '/comment'
                          else (OUT, ['item', 'label', 'time'], [d['item'], d['label']]))
        new = not dst.exists()
        with open(dst, 'a', newline='') as f:
            w = csv.writer(f)
            if new:
                w.writerow(head)
            w.writerow(row + [pd.Timestamp.now().isoformat(timespec='seconds')])
        self.send('{}')


if __name__ == '__main__':
    OUT = Path(sys.argv[2])
    CMT = OUT.with_name(OUT.stem + '_comments.csv')
    OUT.parent.mkdir(parents=True, exist_ok=True)
    import geopandas as gpd
    q = pd.read_csv(sys.argv[1]).fillna('').astype({'item': int})
    it = gpd.read_parquet(ROOT / os.environ.get('KASSEN_ITEMS', 'data/audit/c1_items.parquet')).set_index('item')
    ll = it.geometry.representative_point().to_crs(4326)
    q['lat'], q['lon'] = ll.y.reindex(q.item).round(6).values, ll.x.reindex(q.item).round(6).values
    QUEUE = q.to_dict('records')
    port = int(sys.argv[3]) if len(sys.argv) > 3 else 8812
    print(f'http://localhost:{port}  ({len(QUEUE)} items)')
    host = __import__('os').environ.get('KASSEN_HOST', '127.0.0.1')
    ThreadingHTTPServer((host, port), App).serve_forever()
