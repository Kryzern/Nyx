"""Viewer for run folders written by runlog.py.

    python runview.py                  rebuild every run page + results/runs/index.html
    python runview.py <run folder>     rebuild one run page

Each page is a static file (open it in any browser, no server): the screen recording with our
cursor, scrubbable, next to what the model was shown at that moment, and the full event list
(tool calls, results exactly as the model got them, speech, refusals, timing, tokens).
"""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path

import runlog


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    return rows


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _embed(data) -> str:
    return json.dumps(data, ensure_ascii=False).replace("</", "<\\/")


def build(folder: Path) -> Path:
    folder = Path(folder)
    data = {"meta": _read_json(folder / "meta.json"), "result": _read_json(folder / "result.json"),
            "events": _read_jsonl(folder / "events.jsonl"), "rec": _read_jsonl(folder / "rec" / "index.jsonl")}
    page = PAGE.replace("/*DATA*/null", _embed(data)).replace(
        "<!--TITLE-->", html.escape(data["meta"].get("goal") or folder.name))
    out = folder / "index.html"
    out.write_text(page, encoding="utf-8")
    return out


def build_index(base: Path | None = None) -> Path:
    base = Path(base or runlog.runs_dir())
    rows = []
    for d in sorted((p for p in base.iterdir() if p.is_dir()), reverse=True):
        meta, res = _read_json(d / "meta.json"), _read_json(d / "result.json")
        rows.append({"dir": d.name, "goal": meta.get("goal", ""), "started": meta.get("started", ""),
                     "brain": meta.get("brain", ""), "window": meta.get("window_title", ""),
                     "status": res.get("status", "running?"), "seconds": res.get("seconds"),
                     "calls": res.get("calls"), "tokens": res.get("total_tokens"),
                     "answer": res.get("answer", "")})
    out = base / "index.html"
    out.write_text(INDEX.replace("/*ROWS*/null", _embed(rows)), encoding="utf-8")
    return out


STYLE = """
:root{--bg:#0b0d12;--panel:#12151d;--line:#232836;--text:#d9dee8;--dim:#7d8597;--ok:#3ddc97;
--bad:#ff6b6b;--warn:#f5b94a;--info:#3dc8ff;--you:#c49bff}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);
font:13px/1.45 "Segoe UI",system-ui,sans-serif}
a{color:var(--info);text-decoration:none}a:hover{text-decoration:underline}
.pill{display:inline-block;padding:1px 8px;border-radius:999px;border:1px solid var(--line);
font-size:11px;color:var(--dim);margin-right:4px}
.s-done{color:var(--ok);border-color:#1f5c44}.s-bad{color:var(--bad);border-color:#5c2626}
.s-mid{color:var(--warn);border-color:#5c4a1f}
"""

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Run · <!--TITLE--></title>
<style>""" + STYLE + """
header{padding:12px 16px;border-bottom:1px solid var(--line);display:flex;gap:16px;align-items:baseline;flex-wrap:wrap}
header h1{font-size:15px;margin:0;font-weight:600}
main{display:grid;grid-template-columns:minmax(0,1fr) 460px;height:calc(100vh - 50px)}
#left{display:flex;flex-direction:column;min-width:0;border-right:1px solid var(--line)}
#stage{flex:1;position:relative;background:#05060a;min-height:0}
#stage img{position:absolute;inset:0;width:100%;height:100%;object-fit:contain}
#seen{position:absolute;right:10px;bottom:10px;width:34%;border:1px solid var(--line);border-radius:8px;
background:#000;box-shadow:0 6px 24px #000a;cursor:zoom-in}
#seen img{position:static;width:100%;height:auto;display:block;border-radius:8px}
#seen .cap{position:absolute;left:6px;top:4px;font-size:11px;color:#fff;text-shadow:0 1px 2px #000}
#seen.big{width:auto;inset:10px;cursor:zoom-out}#seen.big img{height:100%;object-fit:contain}
#bar{padding:8px 12px;border-top:1px solid var(--line);background:var(--panel)}
#track{position:relative;height:34px;cursor:pointer;margin-top:6px}
#track .rail{position:absolute;left:0;right:0;top:15px;height:4px;background:var(--line);border-radius:2px}
#track .m{position:absolute;top:6px;width:3px;height:22px;border-radius:2px;opacity:.85}
#track .head{position:absolute;top:0;width:2px;height:34px;background:#fff}
.ctl{display:flex;gap:8px;align-items:center}
button{background:#1b2030;color:var(--text);border:1px solid var(--line);border-radius:6px;padding:3px 10px;cursor:pointer}
button.on{border-color:var(--info);color:var(--info)}
#right{display:flex;flex-direction:column;min-height:0}
#filters{padding:8px;border-bottom:1px solid var(--line);display:flex;gap:4px;flex-wrap:wrap}
#list{flex:1;overflow:auto;min-height:0}
.ev{padding:4px 10px;border-bottom:1px solid #161a24;cursor:pointer;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.ev:hover{background:#161a24}.ev.sel{background:#1a2133}
.ev .t{color:var(--dim);display:inline-block;width:52px;font-variant-numeric:tabular-nums}
.k-you{color:var(--you)}.k-slipstream,.k-nyx{color:#9fe6ff}.k-bad{color:var(--bad)}.k-ok{color:var(--ok)}
.k-warn{color:var(--warn)}.k-dim{color:var(--dim)}
#detail{height:38%;overflow:auto;border-top:1px solid var(--line);padding:8px 10px;background:var(--panel)}
#detail pre{margin:0;white-space:pre-wrap;word-break:break-word;font:12px/1.4 Consolas,monospace}
</style></head><body>
<header><h1 id="goal"></h1><span id="facts"></span><a href="../index.html">all runs</a></header>
<main><section id="left"><div id="stage"><img id="rec" alt=""><div id="seen" title="what the model was shown (click to enlarge)">
<span class="cap">model saw</span><img id="seenimg" alt=""></div></div>
<div id="bar"><div class="ctl"><button id="play">Play</button><button data-sp="1" class="on">1x</button>
<button data-sp="2">2x</button><button data-sp="4">4x</button><span id="clock" class="pill"></span>
<span class="pill">← → step events · space play</span></div><div id="track"><div class="rail"></div></div></div></section>
<section id="right"><div id="filters"></div><div id="list"></div><div id="detail"><pre id="det">Click an event.</pre></div></section></main>
<script>
const D=/*DATA*/null;const ev=D.events||[],rec=D.rec||[],meta=D.meta||{},res=D.result||{};
const end=Math.max(res.seconds||0,...ev.map(e=>e.t||0),...rec.map(r=>r.t||0),1);
const $=s=>document.querySelector(s);
const st=String(res.status||'running?');
const cls=st==='done'?'s-done':['unverified','max_calls','timeout','commit_barrier'].includes(st)?'s-mid':'s-bad';
$('#goal').textContent=meta.goal||'(voice / no goal)';
$('#facts').innerHTML=[`<span class="pill ${cls}">${st}</span>`,
 `<span class="pill">${(res.seconds||0).toFixed?res.seconds.toFixed(1):res.seconds}s</span>`,
 res.calls!=null?`<span class="pill">${res.calls} calls</span>`:'',
 res.total_tokens!=null?`<span class="pill">${res.total_tokens} tokens</span>`:'',
 meta.brain?`<span class="pill">${meta.brain}</span>`:'', meta.model?`<span class="pill">${meta.model}</span>`:'',
 meta.window_title?`<span class="pill">${esc(meta.window_title).slice(0,60)}</span>`:'',
 res.answer?`<span class="pill">answer: ${esc(String(res.answer)).slice(0,120)}</span>`:''].join('');
function esc(s){return String(s).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]))}
function bad(e){const s=JSON.stringify(e);return /refus|error|stall|halt|fail|not_done|parts_left|bounced|cancel/i.test(s)}
function label(e){
 if(e.kind==='tool_call')return `→ ${e.name} ${JSON.stringify(e.args||{}).slice(0,160)}`+(e.think_ms!=null?`  (think ${e.think_ms} ms)`:'');
 if(e.kind==='tool_result'){const r=e.response||{};return `← ${e.name}: ${r.status||(r.ok?'ok':'')} ${r.reason||r.message||''}`.slice(0,220)}
 if(e.kind==='frame')return `frame ${e.file.split('/').pop()} ${e.via||''} ${e.w||''}x${e.h||''}`;
 if(e.kind==='usage')return `tokens prompt=${e.prompt} out=${e.out} think=${e.think}`;
 if(e.kind==='act_timing')return 'timing '+Object.entries(e.phases||{}).map(([k,v])=>k+'='+v).join(' ');
 if(e.kind==='status')return `status: ${e.state} · ${e.caption||''}`;
 if(e.kind==='intro')return 'intro sent to the model ('+(e.text||'').length+' chars)';
 if(e.kind==='result')return `RESULT ${e.status} ${e.answer||''}`;
 return e.text||e.kind}
function kcls(e){if(e.kind==='you')return 'k-you';if(e.kind==='slipstream'||e.kind==='nyx')return 'k-slipstream';
 if(e.kind==='tool_result'||e.kind==='call')return bad(e)?'k-bad':'k-ok';
 if(['frame','usage','act_timing','status'].includes(e.kind))return 'k-dim';if(bad(e))return 'k-warn';return ''}
const groups={all:()=>true,calls:e=>['tool_call','tool_result','call'].includes(e.kind),
 speech:e=>['you','slipstream','nyx','voice'].includes(e.kind),problems:e=>bad(e)&&e.kind!=='frame',
 timing:e=>['act_timing','usage','call'].includes(e.kind),frames:e=>e.kind==='frame'};
let filt='all',sel=-1,t=0,playing=false,speed=1;
const fdiv=$('#filters');for(const g in groups){const b=document.createElement('button');b.textContent=g;
 b.onclick=()=>{filt=g;[...fdiv.children].forEach(x=>x.classList.toggle('on',x===b));draw()};if(g==='all')b.classList.add('on');fdiv.appendChild(b)}
function draw(){const L=$('#list');L.innerHTML='';ev.forEach((e,i)=>{if(!groups[filt](e))return;const d=document.createElement('div');
 d.className='ev '+kcls(e)+(i===sel?' sel':'');d.dataset.i=i;d.innerHTML=`<span class="t">${(e.t||0).toFixed(2)}</span>${esc(label(e))}`;
 d.onclick=()=>pick(i);L.appendChild(d)})}
function pick(i){sel=i;const e=ev[i];$('#det').textContent=JSON.stringify(e,null,2);seek(e.t||0);
 document.querySelectorAll('.ev').forEach(x=>x.classList.toggle('sel',+x.dataset.i===i))}
const track=$('#track');const head=document.createElement('div');head.className='head';track.appendChild(head);
ev.forEach(e=>{let c=null;if(e.kind==='tool_call')c='var(--info)';else if(e.kind==='tool_result'||e.kind==='call')c=bad(e)?'var(--bad)':'var(--ok)';
 else if(e.kind==='you')c='var(--you)';if(!c)return;const m=document.createElement('div');m.className='m';m.style.left=(100*e.t/end)+'%';
 m.style.background=c;m.title=label(e);track.appendChild(m)});
track.onclick=x=>{const r=track.getBoundingClientRect();seek(end*(x.clientX-r.left)/r.width)};
function before(arr,tt){let lo=0,hi=arr.length-1,a=-1;while(lo<=hi){const m=(lo+hi)>>1;if(arr[m].t<=tt){a=m;lo=m+1}else hi=m-1}return a}
const frames=ev.filter(e=>e.kind==='frame');
function seek(tt){t=Math.max(0,Math.min(end,tt));head.style.left=(100*t/end)+'%';$('#clock').textContent=t.toFixed(2)+' / '+end.toFixed(1)+' s';
 const r=Math.max(before(rec,t),rec.length?0:-1);if(r>=0){const src='rec/'+rec[r].f;if(!$('#rec').src.endsWith(src))$('#rec').src=src}
 const f=Math.max(before(frames,t),frames.length?0:-1);$('#seen').style.display=f>=0?'':'none';if(f>=0){const src=frames[f].file;if(!$('#seenimg').src.endsWith(src))$('#seenimg').src=src;
 document.querySelector('#seen .cap').textContent='model saw · '+frames[f].t.toFixed(2)+' s'+(frames[f].background?' (video)':'')}}
$('#seen').onclick=()=>$('#seen').classList.toggle('big');
let last=0;function tick(ts){if(playing){if(last)seek(t+(ts-last)/1000*speed);if(t>=end)toggle()}last=ts;requestAnimationFrame(tick)}
function toggle(){playing=!playing;last=0;$('#play').textContent=playing?'Pause':'Play';if(playing&&t>=end)seek(0)}
$('#play').onclick=toggle;document.querySelectorAll('[data-sp]').forEach(b=>b.onclick=()=>{speed=+b.dataset.sp;
 document.querySelectorAll('[data-sp]').forEach(x=>x.classList.toggle('on',x===b))});
document.onkeydown=k=>{if(k.key===' '){k.preventDefault();toggle()}const vis=ev.map((e,i)=>i).filter(i=>groups[filt](ev[i]));
 if(k.key==='ArrowDown'||k.key==='ArrowRight'){const n=vis.find(i=>i>sel);if(n!=null)pick(n)}
 if(k.key==='ArrowUp'||k.key==='ArrowLeft'){const n=[...vis].reverse().find(i=>i<sel);if(n!=null)pick(n)}};
draw();seek(0);requestAnimationFrame(tick);
</script></body></html>"""

INDEX = """<!doctype html><html><head><meta charset="utf-8"><title>Runs</title><style>""" + STYLE + """
body{padding:16px}h1{font-size:16px;margin:0 0 12px}table{border-collapse:collapse;width:100%}
td,th{padding:5px 8px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{color:var(--dim);font-weight:500;cursor:pointer}tr:hover td{background:#141824}.num{text-align:right;font-variant-numeric:tabular-nums}
input{background:#141824;border:1px solid var(--line);color:var(--text);padding:5px 8px;border-radius:6px;width:320px;margin-bottom:10px}
</style></head><body><h1>Runs</h1><input id="q" placeholder="filter by goal, status, window"><table><thead><tr>
<th>started</th><th>goal</th><th>status</th><th class="num">s</th><th class="num">calls</th><th class="num">tokens</th><th>brain</th><th>window</th></tr></thead>
<tbody id="rows"></tbody></table><script>
const R=/*ROWS*/null;function esc(s){return String(s??'').replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]))}
function draw(){const q=document.getElementById('q').value.toLowerCase();document.getElementById('rows').innerHTML=R.filter(r=>
 !q||JSON.stringify(r).toLowerCase().includes(q)).map(r=>{const s=String(r.status);const c=s==='done'?'s-done':
 ['unverified','max_calls','timeout','commit_barrier'].includes(s)?'s-mid':'s-bad';return `<tr><td>${esc(r.started.replace('T',' '))}</td>
 <td><a href="${encodeURI(r.dir)}/index.html">${esc(r.goal||'(voice)')}</a></td><td><span class="pill ${c}">${esc(s)}</span></td>
 <td class="num">${r.seconds!=null?(+r.seconds).toFixed(1):''}</td><td class="num">${r.calls??''}</td><td class="num">${r.tokens??''}</td>
 <td>${esc(r.brain)}</td><td>${esc(String(r.window).slice(0,50))}</td></tr>`}).join('')}
document.getElementById('q').oninput=draw;draw();
</script></body></html>"""


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(build(Path(sys.argv[1])))
    else:
        base = runlog.runs_dir()
        base.mkdir(parents=True, exist_ok=True)
        for d in base.iterdir():
            if d.is_dir() and (d / "events.jsonl").exists():
                build(d)
        print(build_index(base))
