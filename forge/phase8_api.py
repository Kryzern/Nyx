"""Score a hosted vision model on the same fixed Pro targets. Public benchmark images only."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import re
import statistics
import sys
import threading
import time

from PIL import Image

from phase8_base import BASE, OUT, hit, subset
from phase8_diag import around, oracle
# After the Forge imports: both folders contain modules with the same names.
sys.path.append(str(Path(__file__).resolve().parents[1]/"nyx"))
from api_brain import DEFAULT_BASE, DEFAULT_MODEL, Api, api_key


# This model answers on a 0-1000 grid whatever units are requested; a JSON schema confuses it.
SHORT = ("Localize an element on the GUI image and output a click position.\n"
         " * Answer with only JSON: {{\"x\": <0-1000>, \"y\": <0-1000>}}, normalized to the image size.\n"
         " Your target is:\n{label}")
local = threading.local()


def look(image,label,effort,key):
    """One request. Returns a normalized point, milliseconds, the reply and token counts."""
    if not hasattr(local,"api"):
        local.api = Api(DEFAULT_BASE,key)
    buf = io.BytesIO()
    image.save(buf,"JPEG",quality=95,subsampling=0)
    url = "data:image/jpeg;base64,"+base64.b64encode(buf.getvalue()).decode()
    body = dict(model=DEFAULT_MODEL,temperature=0,max_tokens=3000,messages=[dict(role="user",content=[
        dict(type="image_url",image_url=dict(url=url)),dict(type="text",text=SHORT.format(label=label))])])
    if effort:
        body["reasoning_effort"] = effort
    start = time.perf_counter()
    r = local.api.chat(body)
    ms = (time.perf_counter()-start)*1000
    reply = r["choices"][0]["message"].get("content") or ""
    found = re.findall(r'"x"\s*:\s*(-?[\d.]+)[^{}]*?"y"\s*:\s*(-?[\d.]+)',reply)
    xy = [float(v)/1000 for v in found[-1]] if found else None
    use = r.get("usage",{})
    return xy,ms,reply[-160:],use.get("prompt_tokens") or 0,use.get("completion_tokens") or 0


def ask(row,style,effort,key):
    with Image.open(BASE/"images"/row["image"]) as im:
        image = im.convert("RGB")
    try:
        if style=="oracle":     # A ceiling: the label box picks the close-up, as in phase8_diag.
            rect = oracle(image.size,row["box"],(672,384))
            xy,ms,reply,given,out = look(image.crop(rect).resize((1344,768),Image.Resampling.LANCZOS),
                                         row["label"],effort,key)
            if xy is not None:
                xy = [(rect[k]+xy[k]*(rect[k+2]-rect[k]))/image.size[k] for k in (0,1)]
        else:
            xy,ms,reply,given,out = look(image,row["label"],effort,key)
        first = xy
        if style=="zoom" and xy is not None:
            rect = around(image.size,xy,(image.width//3,image.height//3))
            close,more,reply,g,o = look(image.crop(rect).resize((1344,768),Image.Resampling.LANCZOS),
                                        row["label"],effort,key)
            ms,given,out = ms+more,given+g,out+o
            if close is not None:
                xy = [(rect[k]+close[k]*(rect[k+2]-rect[k]))/image.size[k] for k in (0,1)]
    except Exception as exc:
        return dict(id=row["id"],error=str(exc)[:200],hit=False,xy=None)
    return dict(id=row["id"],box=row["box"],size=image.size,xy=xy,first=first,hit=hit(xy,row["box"]),
                first_hit=hit(first,row["box"]),ms=ms,reply=reply,prompt=given,out=out)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("style",choices=("once","zoom","oracle"))
    p.add_argument("--effort",default="")
    p.add_argument("--limit",type=int)
    p.add_argument("--workers",type=int,default=4)
    a = p.parse_args()
    rows = subset(json.loads((BASE/"manifest.json").read_bytes()),5)
    if a.limit:        # an even spread over apps, not the first screens in the file
        rows = rows[::max(1,len(rows)//a.limit)][:a.limit]
    key = api_key("FIREWORKS_API_KEY")
    with ThreadPoolExecutor(a.workers) as pool:
        out = list(pool.map(lambda r:ask(r,a.style,a.effort,key),rows))
    name = f"api-deepseek1214-{a.style}-{a.effort or 'default'}-{len(rows)}.json"
    (OUT/name).write_text(json.dumps(out))
    ok = [r for r in out if "error" not in r]
    print(name,"first look",sum(r["first_hit"] for r in ok),"hits",sum(r["hit"] for r in out),"/",len(out),"errors",len(out)-len(ok),"no answer",
          sum(r["xy"] is None for r in ok),"median ms",round(statistics.median(r["ms"] for r in ok)) if ok else None,
          "tokens in/out",ok and [round(statistics.median(r[k] or 0 for r in ok)) for k in ("prompt","out")],
          [r["error"] for r in out if "error" in r][:2],flush=True)
