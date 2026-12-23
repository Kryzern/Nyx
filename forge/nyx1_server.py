"""nyx-1 for Nyx: one model behind a local door. Nyx runs in its own Python, so it asks over 127.0.0.1.

  python forge/nyx1_server.py [port]

  GET  /health
  POST /where?say=...     body: a PNG (or raw BGRA with ?w=&h=). Back: x, y in the picture, how sure, and the time
  POST /quit              free the graphics memory and leave
  POST /say               body: {"messages": [...], "image": base64, "tools": [...]}. Back: plain text as it is spoken
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import base64
import io
import json
import sys
import threading
import time
from urllib.parse import parse_qs, urlsplit

from PIL import Image
import torch

from nyx1_one import One

PORT = 8799


class Door(BaseHTTPRequestHandler):
    one,busy = None,threading.Lock()                        # One click at a time; talking has its own turn
    voice = threading.Lock()

    def log_message(self,*a):
        pass

    def back(self,body,kind="application/json",code=200):
        raw = body if isinstance(body,bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type",kind)
        self.send_header("Content-Length",str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def local(self):
        """Only programs on this PC, and no web page: a page's request always carries an Origin."""
        host = (self.headers.get("Host") or "").split(":")[0]
        return host in ("127.0.0.1","localhost") and not self.headers.get("Origin")

    def do_GET(self):
        if not self.local():
            return self.back(dict(error="local only"),code=403)
        self.back(dict(ready=True,gb=round(torch.cuda.memory_reserved()/2**30,1)))

    def do_POST(self):
        if not self.local():
            return self.back(dict(error="local only"),code=403)
        url,size = urlsplit(self.path),int(self.headers.get("Content-Length") or 0)
        if not 0<size<80_000_000:
            return self.back(dict(error="size"),code=400)
        q,raw = {k:v[0] for k,v in parse_qs(url.query).items()},self.rfile.read(size)
        try:
            if url.path=="/where":
                return self.back(self.where(q,raw))
            if url.path=="/quit":
                self.back(dict(bye=True))
                return threading.Thread(target=self.server.shutdown).start()
            if url.path=="/say":
                return self.say(json.loads(raw))
        except (ValueError,OSError,KeyError) as e:
            return self.back(dict(error=str(e)[:200]),code=400)
        self.back(dict(error="no such door"),code=404)

    def where(self,q,raw):
        start = time.perf_counter()
        if "w" in q:
            image = Image.frombuffer("RGB",(int(q["w"]),int(q["h"])),raw,"raw","BGRX",0,1)
        else:
            image = Image.open(io.BytesIO(raw)).convert("RGB")
        with self.busy,self.one.quiet(),torch.no_grad():
            spots,sure = self.one.spots(image,q["say"]),self.one.sure
        x,y = spots[0][:2]
        return dict(x=x,y=y,sure=round(float(sure),3),spots=[[round(float(v),1) for v in s] for s in spots],
                    ms=round((time.perf_counter()-start)*1000))

    def say(self,body):
        image = body.get("image")
        image = Image.open(io.BytesIO(base64.b64decode(image))).convert("RGB") if image else None
        self.send_response(200)
        self.send_header("Content-Type","text/plain; charset=utf-8")
        self.end_headers()
        with self.voice:
            for part in self.one.say(body["messages"],image,tools=body.get("tools"),most=int(body.get("most",400)),heat=float(body.get("heat",0))):
                self.wfile.write(part.encode())
                self.wfile.flush()


if __name__=="__main__":
    port = int(sys.argv[1]) if len(sys.argv)>1 else PORT
    Door.one = One()
    with torch.no_grad():
        Door.one.record()
        Door.one.spots(Image.new("RGB",(1920,1080),"white"),"the start button")     # The first click compiles
    torch.cuda.empty_cache()
    print(f"nyx-1 on http://127.0.0.1:{port}",flush=True)
    ThreadingHTTPServer(("127.0.0.1",port),Door).serve_forever()
