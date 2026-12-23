"""A live page for the newest training run: http://127.0.0.1:8797

Only reads log files, so it cannot slow or disturb training. This PC only. `python watch.py [port]`
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import subprocess
import sys
import time

RUNS = Path(__file__).resolve().parent.parent/"results"/"nyx_phase11"
BEST = {447:328,784:519}             # Our best model, on the small practice clicks alone and with the big-screen ones
LINE = re.compile(r"^(\d+) / (\d+) loss ([\d.]+) reward ([\d.]+).*? min ([\d.]+)",re.M)
gpu = dict(at=0,text="")


def heat():
    if time.time()-gpu["at"]>10:
        try:
            out = subprocess.run(["nvidia-smi","--query-gpu=temperature.gpu,utilization.gpu","--format=csv,noheader,nounits"],
                                 capture_output=True,text=True,timeout=5,creationflags=0x08000000).stdout.split(",")
            gpu.update(text=f"{round(float(out[0]))}°C, {int(out[1])}% busy")
        except Exception:
            gpu.update(text="")
        gpu["at"] = time.time()
    return gpu["text"]


def state():
    logs = [p for p in RUNS.glob("*.log") if (RUNS/p.stem).is_dir()]
    if not logs:
        return dict(name=None)
    path = max(logs,key=lambda p:p.stat().st_mtime)
    text = path.read_text(encoding="utf8",errors="replace")
    rows = [(int(a),int(b),float(e)) for a,b,_,_,e in LINE.findall(text)]
    log = {}
    try:
        log = json.loads((RUNS/path.stem/"log.json").read_text(encoding="utf8"))
    except (OSError,ValueError):
        pass
    done,total = rows[-1][:2] if rows else (0,0)
    session = rows[:1]
    for r in rows[1:]:                          # Minutes restart from zero when a run is resumed
        session = session+[r] if r[2]>=session[-1][2] else [r]
    left = None
    if len(session)>1 and session[-1][2]>session[0][2]:
        left = (total-done)*(session[-1][2]-session[0][2])/(session[-1][0]-session[0][0])
    quiet = time.time()-path.stat().st_mtime
    status = "finished" if re.search(r"^DONE",text,re.M) else "stopped with an error" if re.search(r"^\w*Error",text,re.M) \
        else "quiet" if quiet>900 else "training"
    return dict(name=path.stem,done=done,total=total,left=left,status=status,gpu=heat(),best=BEST[log["checks"][-1]["n"] if log.get("checks") else 784],
                exams=log.get("exams") or [dict(screen=q["screen"],n=sum(q[k]["n"] for k in ("small","big")),right=sum(q[k]["first"] for k in ("small","big")),
                      chance=sum(q[k]["first"] for k in ("small","big"))/sum(q[k]["n"] for k in ("small","big"))) for q in log.get("scans",[])],checks=[dict(screen=c["screen"],hits=c["hits"],n=c["n"]) for c in log.get("checks",[])])


PAGE = r"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Nyx-1 live</title><style>
:root{color-scheme:dark;--bg:#0b0b0c;--card:#151517;--line:#2a2a2e;--ink:#f3f3f4;--mid:#a5a5ac;--low:#74747c}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 "Segoe UI",system-ui,sans-serif}
main{max-width:760px;margin:0 auto;padding:32px 20px;display:grid;gap:16px}
header{display:flex;gap:8px;align-items:center;flex-wrap:wrap}h1{font-size:18px;font-weight:600;margin:0 auto 0 0}
.pill{border:1px solid var(--line);border-radius:99px;padding:3px 12px;color:var(--mid);font-size:13px}
section{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:20px}
h2{font-size:13px;font-weight:500;color:var(--mid);margin:0 0 4px}.big{font-size:44px;font-weight:600;line-height:1.15}
.note{color:var(--mid);margin:4px 0 0}.bar{height:8px;border-radius:8px;background:var(--line);overflow:hidden;margin:10px 0 8px}
.bar i{display:block;height:100%;background:var(--ink);border-radius:8px}svg{display:block;width:100%;height:auto;margin-top:14px;touch-action:none}
text{fill:var(--low);font-size:12px}#tip{position:fixed;pointer-events:none;background:#232327;border:1px solid #3a3a40;border-radius:8px;padding:6px 10px;font-size:13px;display:none}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{text-align:left;padding:5px 0;border-top:1px solid var(--line);font-weight:400}th{color:var(--mid);border:0}
summary{cursor:pointer;color:var(--mid);margin-top:12px}</style>
<main><header><h1 id="name">Nyx-1</h1><span class="pill" id="status"></span><span class="pill" id="gpu"></span></header>
<section><h2>Smartness: chance of landing a click he has never trained on</h2><div class="big" id="now">–</div><p class="note" id="say"></p>
<svg id="chart" viewBox="0 0 700 240" role="img" aria-label="Quick exam results over training"></svg>
<details><summary>Show the numbers</summary><table id="rows"></table></details></section>
<section><h2>Progress</h2><div id="prog"></div><div class="bar"><i id="fill" style="width:0"></i></div><p class="note" id="eta"></p></section>
<section><h2>Big practice check</h2><div id="checks"></div></section></main><div id="tip"></div>
<script>
const $=i=>document.getElementById(i),pc=v=>(100*v).toFixed(1)+"%";let D=null,X,Y;
function draw(){const e=D.exams,s=$("chart");if(!e.length){s.style.display="none";return}s.style.display="";
 const v=e.map(q=>q.chance),lo=Math.floor((Math.min(...v)-.02)*50)/50,hi=Math.ceil((Math.max(...v)+.02)*50)/50,T=D.total||1;
 X=n=>44+n/T*640;Y=c=>208-(c-lo)/(hi-lo)*190;let h="";
 for(let k=0;k<=4;k++){const c=lo+(hi-lo)*k/4;h+=`<line x1="44" x2="684" y1="${Y(c)}" y2="${Y(c)}" stroke="#222226"/><text x="36" y="${Y(c)+4}" text-anchor="end">${(100*c).toFixed(hi-lo<.08?1:0)}%</text>`}
 h+=`<text x="44" y="232">0 screens</text><text x="684" y="232" text-anchor="end">${T.toLocaleString()} screens</text>`;
 const b=Y(e[0].chance);h+=`<line x1="44" x2="684" y1="${b}" y2="${b}" stroke="#a5a5ac" stroke-dasharray="5 5"/><text x="684" y="${b-7}" text-anchor="end" style="fill:#a5a5ac">our best model</text>`;
 h+=`<polyline fill="none" stroke="#f3f3f4" stroke-width="2" stroke-linejoin="round" points="${e.map(q=>X(q.screen)+","+Y(q.chance)).join(" ")}"/>`;
 h+=e.map(q=>`<circle cx="${X(q.screen)}" cy="${Y(q.chance)}" r="4.5" fill="#f3f3f4" stroke="#151517" stroke-width="2"/>`).join("");s.innerHTML=h}
$("chart").onpointermove=a=>{if(!D||!D.exams.length)return;const r=$("chart").getBoundingClientRect(),x=(a.clientX-r.left)*700/r.width;
 const q=D.exams.reduce((m,k)=>Math.abs(X(k.screen)-x)<Math.abs(X(m.screen)-x)?k:m),t=$("tip");
 t.textContent=`After ${q.screen} screens: ${pc(q.chance)} chance, ${q.right} of ${q.n} right`;t.style.display="block";
 t.style.left=Math.min(a.clientX+14,innerWidth-t.offsetWidth-8)+"px";t.style.top=a.clientY-42+"px"};
$("chart").onpointerleave=()=>$("tip").style.display="none";
async function go(){try{D=await(await fetch("/data")).json()}catch{$("status").textContent="page server is off";return}
 if(!D.name){$("status").textContent="no runs yet";return}
 $("name").textContent="Nyx-1 · "+D.name;$("status").textContent=D.status;$("gpu").textContent=D.gpu;$("gpu").hidden=!D.gpu;
 const e=D.exams;if(e.length){const a=e[0],z=e[e.length-1],d=100*(z.chance-a.chance);$("now").textContent=pc(z.chance);
  $("say").textContent=e.length<2?`That is our best model's score (${a.right} of ${a.n} right). Training has to beat it.`
   :`${Math.abs(d)<.05?"Level with":Math.abs(d).toFixed(1)+" points "+(d>0?"above":"below")} our best model. ${z.right} of ${z.n} right, against ${a.right}. Small wiggles are normal.`}
 else $("say").textContent="No quick exam yet.";
 $("rows").innerHTML="<tr><th>Screens</th><th>Chance</th><th>Right</th></tr>"+e.map(q=>`<tr><td>${q.screen}</td><td>${pc(q.chance)}</td><td>${q.right} of ${q.n}</td></tr>`).join("");
 $("prog").textContent=`${D.done.toLocaleString()} of ${D.total.toLocaleString()} screens`;$("fill").style.width=(D.total?100*D.done/D.total:0)+"%";
 $("eta").textContent=D.status==="training"&&D.left?`About ${D.left>90?(D.left/60).toFixed(1)+" hours":Math.round(D.left)+" minutes"} of training left, plus checks.`:"";
 $("checks").innerHTML=(D.checks.length?D.checks.map(c=>`<div>After ${c.screen} screens: <b>${c.hits} of ${c.n}</b>, ${c.hits>D.best?"beats":c.hits==D.best?"ties":"below"} our best</div>`).join(""):"<div>None yet.</div>")+`<p class="note">Score to beat: ${D.best}. This one decides if he replaces our best model.</p>`;draw()}
go();setInterval(go,5000)</script></html>"""


class Page(BaseHTTPRequestHandler):
    def do_GET(self):
        data = self.path.split("?")[0]=="/data"
        body = (json.dumps(state()) if data else PAGE).encode()
        self.send_response(200)
        self.send_header("Content-Type","application/json" if data else "text/html; charset=utf-8")
        self.send_header("Cache-Control","no-store")
        self.send_header("Content-Length",str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self,*_):
        pass


if __name__=="__main__":
    ThreadingHTTPServer(("127.0.0.1",int(sys.argv[1]) if len(sys.argv)>1 else 8797),Page).serve_forever()
