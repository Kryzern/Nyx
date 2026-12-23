"""Icon practice from open-source programs: real command names, real icons, drawn toolbars.

`python phase12_icons.py names` pairs each command with its icon files -> D:/nyx_data/icons/commands.json
`python phase12_icons.py pages 1200` lays them out as program windows, `render` pictures them, `stage` filters and indexes them.
Programs known to be in ScreenSpot-Pro are left out. Icons keep their own licences (GPL, LGPL, MPL, CC): check before a release.
"""
import base64
from collections import defaultdict
import html
import json
from pathlib import Path
import random
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

BASE = Path("D:/nyx_data/icons")
SRC = BASE/"src"
clean = lambda s:re.sub(r"\s+"," ",re.sub(r"(\.\.\.|…)$","",re.sub(r"&(?=\w)|~","",html.unescape(s)).strip())).strip()


def libreoffice():
    root,names = SRC/"libreoffice",defaultdict(set)
    for f in root.glob("officecfg/registry/data/org/openoffice/Office/UI/*Commands.xcu"):
        for node in ET.parse(f).iter("node"):
            cmd = node.get("{http://openoffice.org/2001/registry}name","")
            if not cmd.startswith(".uno:") or "?" in cmd:
                continue
            for prop in node.findall("prop"):
                kind = prop.get("{http://openoffice.org/2001/registry}name")
                if kind in ("TooltipLabel","Label","ContextLabel"):
                    v = prop.find("value")
                    if v is not None and v.text:
                        names[cmd[5:].lower()].add((dict(TooltipLabel=0,ContextLabel=1,Label=2)[kind],clean(v.text)))
    styles = [p for p in root.glob("icon-themes/*_svg/cmd")]
    for cmd,some in names.items():
        icons = {}
        for s in styles:
            files = [str(p) for p in (s/"32"/f"{cmd}.svg",s/f"lc_{cmd}.svg",s/f"sc_{cmd}.svg") if p.exists()]
            if files:
                icons[s.parent.name] = files
        yield "libreoffice",cmd,[t for _,t in sorted(some)],icons


def freecad():
    root = SRC/"freecad"
    where = {p.stem.lower():str(p) for p in root.rglob("*.svg")}
    for f in root.rglob("*.cpp"):
        for part in re.split(r"\n(?=\w[\w:]*::\w+\(\))",f.read_text(encoding="utf8",errors="replace")):
            menu = re.search(r'sMenuText\s*=\s*(?:QT_TR_NOOP\()?"([^"]+)"',part)
            pix = re.search(r'sPixmap\s*=\s*"([^"]+)"',part)
            if menu and pix and pix[1].lower() in where:
                yield "freecad",pix[1],[clean(menu[1])],dict(freecad=[where[pix[1].lower()]])
    for f in root.rglob("*.py"):
        text = f.read_text(encoding="utf8",errors="replace")
        for m in re.finditer(r"""["']Pixmap["']\s*:\s*["']([^"']+)["']""",text):
            menu = re.search(r"""["']MenuText["']\s*:\s*(?:\w*\(\s*["'][^"']*["']\s*,\s*)?["']([^"']+)["']""",text[m.start():m.start()+700])
            if menu and m[1].lower() in where:
                yield "freecad",m[1],[clean(menu[1])],dict(freecad=[where[m[1].lower()]])


def krita():
    root,where = SRC/"krita",defaultdict(dict)
    for p in root.rglob("*.svg"):
        tone,name = re.match(r"(light_|dark_)?(?:\d+_)?(.+)",p.stem).groups()
        # A "dark_" picture is drawn in dark ink, for light windows.
        tone = "dark" if tone=="light_" or "-dark" in p.parent.name.lower() else "light"
        where[name.lower()].setdefault("krita_"+tone,[]).append(str(p))
    for f in root.rglob("*.action"):
        for a in ET.parse(f).iter("Action"):
            icon = (a.findtext("icon") or "").strip().lower()
            texts = [clean(a.findtext(k) or "") for k in ("toolTip","text","iconText")]
            if icon in where:
                yield "krita",icon,[t for t in dict.fromkeys(texts) if t],dict(where[icon])


def qgis():
    root = SRC/"qgis"
    for f in root.rglob("*.ui"):
        try:
            tree = ET.parse(f)
        except ET.ParseError:
            continue
        for a in [*tree.iter("action"),*tree.iter("widget")]:
            got = {p.get("name"):p for p in a.findall("property")}
            path = re.search(r":/(images/themes/default/[\w/.-]+\.svg)","".join(got["icon"].itertext())) if "icon" in got else None
            texts = [clean("".join(got[k].itertext())) for k in ("toolTip","text") if k in got]
            texts = [t for t in dict.fromkeys(texts) if t and "<" not in t]
            if path and texts and (root/path[1]).exists():
                yield "qgis",Path(path[1]).stem,texts,dict(qgis=[str(root/path[1])])


def names():
    out,seen = [],set()
    for app in (libreoffice,freecad,krita,qgis):
        n = 0
        for who,cmd,texts,icons in app():
            texts = [t for t in dict.fromkeys(texts) if 3<=len(t)<=60 and re.search("[A-Za-z]{3}",t) and not re.search(r"[%$<>{}|\\]",t)]
            if not texts or not icons or (who,cmd) in seen:
                continue
            seen.add((who,cmd))
            out.append(dict(app=who,cmd=cmd,names=texts[:2],icons=icons))
            n += 1
        print("NAMES",app.__name__,n,[r["names"][0] for r in out[-n::max(1,n//6)]][:6] if n else "")
    (BASE/"commands.json").write_text(json.dumps(out),encoding="utf8")


FONT = ["Segoe UI","Tahoma","Arial","Verdana","Calibri"]
MENU = "File Edit View Insert Format Styles Table Form Tools Window Help Sheet Data Slide Shape Layer Image Select Filter Settings Project Vector Raster Database Plugins Macro Part Sketch".split()
WORDS = "summary total quarter region budget draft layer note section figure result input plan review sample width height offset station survey profile margin source output value average target".split()


SIZES = [((1920,1080),1),((1920,1080),1),((2560,1440),1),((2560,1440),1.25),((3840,2160),1.5),((3840,2160),2),((1600,900),1),((3440,1440),1)]


def page(rng,rows,sizes=SIZES):
    """One program window. Buttons carry data-n, the row they show."""
    app = rng.choices(["libreoffice","freecad","krita","qgis"],[.5,.25,.08,.17])[0]
    pool = [r for r in rows if r["app"]==app]
    style = rng.choice(sorted({s for r in pool for s in r["icons"]}))
    pool = [r for r in pool if style in r["icons"]]
    dark = "dark" in style or style=="krita_dark" or (style in ("freecad","qgis") and rng.random()<.35)
    pool.sort(key=lambda r:r["cmd"].lower())
    size,scale = rng.choice(sizes)
    W,H = round(size[0]/scale),round(size[1]/scale)
    px = rng.choice([16,16,20,24,24,32])
    pad = rng.choice([2,3,4,6])
    want = min(len(pool),rng.randint(30,130))
    # Runs of neighbours by command name, so look-alikes sit together as they do in real toolbars.
    used,runs = set(),[]
    while sum(map(len,runs))<want and len(runs)<60:
        at,n = rng.randrange(len(pool)),rng.randint(3,12)
        run = [r for r in pool[at:at+n] if r["cmd"] not in used]
        used |= {r["cmd"] for r in run}
        if run:
            runs.append(run)
    ink,bg,bar,line,field = ("#e4e4e4",rng.choice(["#1e1e1e","#2b2b2b","#31363b"]),rng.choice(["#2d2d30","#3c3f41","#232629"]),"#4a4a4d","#1a1a1b") if dark \
        else ("#222",rng.choice(["#ffffff","#e9e9ec","#f7f7f7"]),rng.choice(["#f0f0f0","#f6f6f7","#e6e9ee","#ffffff"]),"#c9c9ce","#fff")
    shown = []
    def button(r,px=px,caption=False):
        files = r["icons"][style]
        file = files[-1] if px<=18 else files[min(1,len(files)-1)] if px<=26 else files[0]
        data = base64.b64encode(Path(file).read_bytes()).decode()
        shown.append(r)
        off = " off" if rng.random()<.04 else " on" if rng.random()<.05 else ""
        text = f"<span>{html.escape(r['names'][0])}</span>" if caption else ""
        arrow = "<b>&#9662;</b>" if rng.random()<.08 and not caption else ""
        n = -1 if caption or off==" off" else len(shown)-1
        return f'<i class="b{off}" data-n="{n}"><img width={px} height={px} src="data:image/svg+xml;base64,{data}">{text}{arrow}</i>'
    kind = rng.choice(["bars","bars","bars","ribbon","side"])
    left = right = ""
    if kind=="side" or (kind=="bars" and rng.random()<.5):
        k = max(1,len(runs)//3)
        side,runs = runs[:k],runs[k:]
        cols = rng.choice([1,2,2,3])
        left = f'<div class="side" style="width:{cols*(px+2*pad+4)+8}px">'+"".join(button(r) for run in side for r in run)+"</div>"
    if kind=="ribbon":
        top = '<div class="rib">'+"".join('<div class="grp"><div class="in">'+"".join(button(r,rng.choice([px,px,32]),rng.random()<.18) for r in run)
            +f'</div><em>{rng.choice(MENU)}</em></div>' for run in runs)+"</div>"
    else:
        top = '<div class="bars">'+"".join('<div class="run">'+"".join(button(r) for r in run)
            +(f'<u>{rng.choice(["Liberation Sans","Arial","100%","Default","Layer 1","12 pt","EPSG:4326"])}</u>' if rng.random()<.15 else "")+"</div>" for run in runs)+"</div>"
    if rng.random()<.6:
        right = '<div class="dock"><h4>'+rng.choice(["Properties","Layers","Model","Styles","Tool Options"])+"</h4>"+"".join(
            f"<p>{rng.choice(WORDS).title()} <s>{rng.randint(1,900)}</s></p>" for _ in range(rng.randint(5,16)))+"</div>"
    if app in ("libreoffice","qgis") and rng.random()<.5:
        work = '<table>'+"".join("<tr>"+"".join(f"<td>{rng.choice([rng.choice(WORDS),rng.randint(1,9999),'',''])}</td>" for _ in range(14))+"</tr>" for _ in range(30))+"</table>"
    elif app=="freecad" or rng.random()<.4:
        work = f'<div style="height:100%;background:linear-gradient({"#3b4a63,#10141c" if dark else "#9fb4d8,#eef2fa"})"><div style="position:absolute;left:38%;top:30%;width:22%;height:34%;transform:skewY(-9deg);background:#8d97a8;border:2px solid #333"></div></div>'
    else:
        work = '<div class="paper">'+"".join("<p>"+" ".join(rng.choice(WORDS) for _ in range(rng.randint(25,70))).capitalize()+".</p>" for _ in range(6))+"</div>"
    menu = "".join(f"<span>{m}</span>" for m in ["File","Edit","View",*rng.sample(MENU[3:],rng.randint(3,7)),"Help"])
    doc = f"""<!doctype html><style>*{{box-sizing:border-box}}body{{margin:0;height:100vh;display:flex;flex-direction:column;overflow:hidden;font:{rng.choice([11,12,12,13])}px "{rng.choice(FONT)}";color:{ink};background:{bar}}}
.t{{height:30px;display:flex;align-items:center;padding:0 10px;background:{rng.choice([bar,bg])}}}.t span{{margin-left:auto;letter-spacing:22px}}.m span{{display:inline-block;padding:4px 8px}}
.bars{{display:flex;flex-wrap:wrap;gap:2px 0;padding:2px 4px;border-bottom:1px solid {line}}}.run{{display:flex;align-items:center;border-right:1px solid {line};padding:0 3px}}
.b{{display:inline-flex;align-items:center;justify-content:center;padding:{pad}px;border-radius:{rng.choice([0,2,4])}px;font-style:normal;border:1px solid transparent}}.on{{background:{"#4b6584" if dark else "#cfe3fb"};border-color:{"#6f8fb5" if dark else "#8db8ea"}}}.off img{{opacity:.35;filter:grayscale(1)}}
.b b{{font-size:8px;margin-left:2px}}.b span{{margin-left:4px;white-space:nowrap}}u{{text-decoration:none;border:1px solid {line};background:{field};padding:3px 18px 3px 6px;margin:0 4px}}
.rib{{display:flex;flex-wrap:wrap;border-bottom:1px solid {line};padding:3px}}.grp{{border-right:1px solid {line};padding:2px 6px;text-align:center}}.in{{display:flex;flex-wrap:wrap;max-width:{rng.choice([180,240,320])}px;align-items:center}}em{{font-style:normal;opacity:.65;font-size:11px}}
.w{{flex:1;display:flex;min-height:0}}.side{{border-right:1px solid {line};padding:3px;display:flex;flex-wrap:wrap;align-content:flex-start;overflow:hidden}}.c{{flex:1;position:relative;overflow:hidden;background:{bg}}}
.dock{{width:{rng.randint(190,320)}px;border-left:1px solid {line};padding:6px 10px}}.dock p{{display:flex;margin:5px 0}}s{{text-decoration:none;margin-left:auto;border:1px solid {line};background:{field};width:80px;padding:1px 5px}}h4{{margin:2px 0 8px}}
table{{border-collapse:collapse;background:{field}}}td{{border:1px solid {line};width:110px;height:21px;padding:0 5px}}.paper{{width:62%;margin:24px auto;background:#fff;color:#222;padding:60px 70px;height:100%;font-size:14px;line-height:1.6}}.s{{border-top:1px solid {line};padding:3px 10px}}</style>
<div class="t">{rng.choice(WORDS).title()} {rng.randint(1,40)} - {rng.choice(["Studio","Editor","Workbench","Designer"])}<span>&#8211;&#9633;&#10005;</span></div><div class="m">{menu}</div>{top}<div class="w">{left}<div class="c">{work}</div>{right}</div><div class="s">Ready &nbsp; {rng.randint(1,9)} of {rng.randint(9,40)}</div>"""
    # Only names and pictures that appear once can be asked for.
    pics,words = defaultdict(int),defaultdict(int)
    for r in shown:
        pics[Path(r["icons"][style][0]).read_bytes()] += 1
        for t in {t.casefold() for t in r["names"]}:
            words[t] += 1
    ask = []
    for r in shown:
        ok = [t for t in r["names"] if words[t.casefold()]==1]
        ask.append(rng.choice(ok) if ok and pics[Path(r["icons"][style][0]).read_bytes()]==1 else None)
    return dict(size=[W,H],scale=scale,html=doc,ask=ask,app=app,style=style)


def pages(count):
    rows,rng = json.loads((BASE/"commands.json").read_text(encoding="utf8")),random.Random(5)
    with open(BASE/"pages.jsonl","w",encoding="utf8") as f:
        for i in range(count):
            f.write(json.dumps(dict(key=i,**page(rng,rows)))+"\n")
    print("PAGES",count)


def stage():
    from PIL import Image
    from phase10_data import keep
    asks = {}
    with open(BASE/"pages.jsonl",encoding="utf8") as f:
        for line in f:
            r = json.loads(line)
            if r["app"]!="krita":               # The first batch drew these in the wrong ink for their window
                asks[r["key"]] = [t and t.rstrip(". ") for t in r["ask"]],r["size"]
    def job(r):
        ask,(w,h) = asks[r["key"]]
        out = [[ask[n],[b[0]/w,b[1]/h,b[2]/w,b[3]/h]] for n,b in r["boxes"] if n>=0 and ask[n] and b[3]<h and b[2]<=w]
        return Image.open(BASE/"png"/f"{r['key']}.png"),out
    with open(BASE/"boxes.jsonl",encoding="utf8") as f:
        keep("glyphs",[lambda r=json.loads(line):job(r) for line in f if json.loads(line)["key"] in asks])


if __name__=="__main__":
    if sys.argv[1]=="render":
        (BASE/"png").mkdir(exist_ok=True)
        subprocess.run(["node",str(Path(__file__).with_name("phase12_icons.mjs")),*sys.argv[2:3],str(BASE/"pages.jsonl"),str(BASE/"png"),str(BASE/"boxes.jsonl")],check=True)
    else:
        dict(names=names,pages=lambda:pages(int(sys.argv[2])),stage=stage)[sys.argv[1]]()
