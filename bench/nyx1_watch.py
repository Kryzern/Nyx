"""Live page for nyx1_tasks: every screen, where nyx-1 clicked, and the right control. This PC only.

    python bench/nyx1_watch.py [port]      http://127.0.0.1:8798
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]/"results"/"nyx1_tasks"
NAME = re.compile(r"[\w.-]+")
PAGE = """<!doctype html><meta charset=utf-8><title>nyx-1 test</title><style>
body{margin:0;background:#0c0c0d;color:#e8e8ea;font:15px/1.45 system-ui;padding:24px}h1{font-size:20px;font-weight:600;margin:0}
#sum{color:#a0a0a6;margin:4px 0 20px}#g{display:grid;grid-template-columns:repeat(auto-fill,minmax(420px,1fr));gap:16px}
.c{background:#151517;border-radius:10px;overflow:hidden}.p{position:relative;display:block}.p img{width:100%;display:block}
.b{position:absolute;outline:2px solid #fff;outline-offset:2px;mix-blend-mode:difference}
.d{position:absolute;width:14px;height:14px;margin:-7px;border-radius:50%;background:#fff;border:3px solid #000;box-sizing:border-box;box-shadow:0 0 0 2px #fff}
.t{padding:10px 12px}.t b{font-weight:600}.t span{color:#a0a0a6}.miss{outline:2px solid #e8e8ea}
</style><h1>nyx-1 in real apps</h1><div id=sum>Waiting for the first click</div><div id=g></div><script>
let seen='';const esc=s=>String(s).replace(/[&<>"]/g,c=>'&#'+c.charCodeAt(0)+';');
async function go(){try{const d=await(await fetch('data')).json(),k=JSON.stringify(d);if(k!=seen){seen=k;const r=d.rows.filter(x=>x.at);
sum.textContent=`Run "${d.run}": ${r.filter(x=>x.hit).length} of ${r.length} clicks right. Dot: where it clicked. Box: the right button. Newest first.`;
g.innerHTML=r.reverse().map(x=>{const[w,h]=x.size,f=`${x.task}-${x.step}-${x.hit?'hit':'MISS'}.png`;
return `<div class="c ${x.hit?'':'miss'}"><a class=p href="shot/${d.run}/${f}" target=_blank><img loading=lazy src="shot/${d.run}/${f}">`+
x.boxes.map(b=>`<i class=b style="left:${b[0]/w*100}%;top:${b[1]/h*100}%;width:${(b[2]-b[0])/w*100}%;height:${(b[3]-b[1])/h*100}%"></i>`).join('')+
`<i class=d style="left:${x.at[0]/w*100}%;top:${x.at[1]/h*100}%"></i></a><div class=t><b>${x.hit?(x.first===false?'✓ Right on try '+x.tries.length:'✓ Right'):'✗ Missed'}</b> <span>${esc(x.task)}</span><br>${esc(x.say)}<br><span>${esc(x.how&&x.how!='eyes'?'Used the '+x.how:'Used its eyes')}, ${(x.ms/1000).toFixed(1)} s</span></div></div>`}).join('')}}catch(e){}
setTimeout(go,1500)}go()</script>"""


class Web(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.headers.get("Host","").split(":")[0] not in ("127.0.0.1","localhost"):
            return self.send_error(403)
        parts = self.path.strip("/").split("/")
        if self.path=="/":
            return self.give(PAGE.encode(),"text/html; charset=utf-8")
        if parts==["data"]:
            logs = [f for f in ROOT.glob("*/clicks.json") if not f.parent.name.startswith(("dry","dbg","geo"))]
            if not logs:
                return self.give(b'{"run":"","rows":[]}',"application/json")
            new = max(logs,key=lambda f:f.stat().st_mtime)
            return self.give(json.dumps(dict(run=new.parent.name,rows=json.loads(new.read_text()))).encode(),"application/json")
        if len(parts)==3 and parts[0]=="shot" and all(NAME.fullmatch(q) and ".." not in q for q in parts[1:]):
            f = ROOT/parts[1]/parts[2]
            if f.suffix==".png" and f.is_file():
                return self.give(f.read_bytes(),"image/png")
        self.send_error(404)

    def give(self,data,kind):
        self.send_response(200)
        self.send_header("Content-Type",kind)
        self.send_header("Content-Length",str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self,*a):
        pass


if __name__=="__main__":
    ThreadingHTTPServer(("127.0.0.1",int(sys.argv[1]) if len(sys.argv)>1 else 8798),Web).serve_forever()
