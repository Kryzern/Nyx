"""nyx-1 talking fast: the same weights in a llama.cpp server, with a small helper that guesses words ahead.

Clicks keep their own path in PyTorch. The click branches are only attached during a click, so what nyx-1 says comes from
one fixed set of weights that further click training does not change.

  python forge/nyx1_talk.py                    talk to it
  python forge/nyx1_talk.py --bench            speed of each setup
"""
import argparse
import atexit
import base64
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import statistics
import subprocess
import threading
import time
import urllib.request

HOME = Path(os.environ.get("NYX1_TALK","D:/nyx_data/talk"))
BIN = Path(os.environ.get("NYX1_LLAMA",Path.home()/"inkling-hillclimb/bin/llama-b12675-cuda13-newer"))/"llama-server.exe"
HELP = {"dflash2":("dflash2.gguf",7)}
ASK = ["Write a friendly four-sentence email asking a landlord to fix a leaking kitchen tap.",
       "Explain how a refrigerator works to a curious ten-year-old in about 120 words.",
       "Write a Python function that returns the n most common words in a text file. Add a short example.",
       "I want to rename 200 photos on Windows by date. List the steps, briefly.",
       "A shirt costs $40 and is 15% off, then 8% tax is added. What is the final price? Show the steps.",
       "What are the pros and cons of working from home? Give three of each, one line each.",
       "Tell me a short story about a lighthouse keeper and a lost whale, about 150 words.",
       "Summarise what happens when I type a web address and press enter, in five bullet points."]


class Talk:
    def __init__(self,model="nyx1-q5i.gguf",helper="dflash2",ctx=8192,eyes=False,ahead=None,extra=("--backend-sampling",)):
        self.free = threading.Event()
        self.free.set()
        with socket.socket() as s:
            s.bind(("127.0.0.1",0))
            self.port = s.getsockname()[1]
        cmd = [str(BIN),"-m",str(HOME/model),"-ngl","99","-c",str(ctx),"-np","1","-fa","on","--jinja","--host","127.0.0.1",
               "--port",str(self.port),"--no-webui","-b","512","-ub","128"]    # Small batches save VRAM
        if helper:
            file,n = HELP[helper]
            cmd += ["-md",str(HOME/file),"-ngld","99","--spec-type","draft-"+helper,"--spec-draft-n-max",str(ahead or n),
                    "--spec-draft-p-min","0","--spec-draft-n-ubatch","128"]
        cmd += ["--mmproj",str(HOME/"nyx1-eyes.gguf")] if eyes else ["--no-mmproj"]
        cmd += list(extra)
        self.log = open(HOME/"server.log","w")
        self.p = subprocess.Popen(cmd,stdout=self.log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        atexit.register(self.close)
        end = time.time()+90
        while time.time()<end:
            if self.p.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health",timeout=2) as r:
                    if r.status==200:
                        return
            except OSError:
                time.sleep(.2)
        self.close()
        raise RuntimeError("The talking engine did not start: "+Path(self.log.name).read_text(errors="replace")[-1500:])

    def close(self):
        if self.p.poll() is None:
            self.p.terminate()
            self.p.wait(10)
        self.log.close()

    def post(self,path,body):
        ask = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}",json.dumps(body).encode(),
                                     {"Content-Type":"application/json"})
        return urllib.request.urlopen(ask,timeout=120)

    def prompt(self,messages):
        with self.post("/apply-template",dict(messages=messages,chat_template_kwargs=dict(enable_thinking=False))) as r:
            return json.load(r)["prompt"]

    @contextmanager
    def quiet(self):
        """Clicks go first: anything being said stops here and carries on where it was afterwards."""
        self.free.clear()
        try:
            yield
        finally:
            self.free.set()

    def say(self,messages,image=None,most=400,temperature=0.):
        """Yields text as it comes. Afterwards `last` holds first-word time, tokens and tokens a second."""
        if isinstance(messages,str):
            messages = [dict(role="user",content=messages)]
        start,first,said,count,spent = time.perf_counter(),None,"",0,0.
        more = dict(stream=True,temperature=temperature,cache_prompt=True)
        if image:                                           # Pictures go through the chat route, which cannot pause
            url = "data:image/png;base64,"+base64.b64encode(Path(image).read_bytes()).decode()
            messages = messages[:-1]+[dict(role="user",content=[dict(type="image_url",image_url=dict(url=url)),
                                                                 dict(type="text",text=messages[-1]["content"])])]
        else:
            text = self.prompt(messages)
        done = False
        while not done:
            self.free.wait()
            r = self.post("/v1/chat/completions",dict(more,messages=messages,max_tokens=most,
                          chat_template_kwargs=dict(enable_thinking=False))) if image else \
                self.post("/completion",dict(more,prompt=text+said,n_predict=most-count,timings_per_token=True))
            part_count,t = 0,None
            with r:
                for line in r:
                    if not line.startswith(b"data: {"):
                        continue
                    d = json.loads(line[6:])
                    part = d["choices"][0]["delta"].get("content") if d.get("choices") else d.get("content")
                    t = d.get("timings") or t
                    if part:
                        first = first or time.perf_counter()-start
                        said += part
                        yield part
                    if not image and not self.free.is_set() and not d.get("stop"):
                        break                               # Closing the stream stops the engine
                else:
                    done = True
                if d.get("stop"):
                    done = True
            if t:
                count += t["predicted_n"]
                spent += t["predicted_ms"]/1000
            done = done or count>=most
        self.last = dict(first=first,tokens=count,rate=count/max(spent,1e-9),total=time.perf_counter()-start)


def vram():
    out = subprocess.run(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"],capture_output=True,text=True)
    return int(out.stdout.split()[0])


def bench(setups,out,extra=("--backend-sampling",)):
    rows = []
    for model,helper,ahead in setups:
        base,talk = vram(),Talk(model,helper,ahead=ahead,extra=extra)
        try:
            "".join(talk.say("Say hello.",most=20))
            got = []
            for q in ASK:
                text = "".join(talk.say(q))
                got.append(dict(talk.last,ask=q,text=text))
            n,spent = sum(g["tokens"] for g in got),sum(g["tokens"]/g["rate"] for g in got)
            row = dict(model=model,helper=helper,ahead=ahead,rate=n/spent,slowest=min(g["rate"] for g in got),
                       fastest=max(g["rate"] for g in got),first=statistics.median(g["first"] for g in got),vram=vram()-base,said=got)
        finally:
            talk.close()
        rows.append(row)
        print("TALK",model,helper or "alone",ahead or "",f"{row['rate']:.0f} tokens a second ({row['slowest']:.0f}-{row['fastest']:.0f}),",
              f"first word {row['first']*1000:.0f} ms, {row['vram']} MB",flush=True)
    Path(out).write_text(json.dumps(rows,indent=1),encoding="utf-8")


if __name__=="__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--bench",nargs="*",help="model:helper:ahead, for example nyx1-q8.gguf:dflash2:7")
    a.add_argument("--out",default=str(HOME/"bench.json"))
    a.add_argument("--extra",default="--backend-sampling",help="more llama-server options, for tuning")
    args = a.parse_args()
    if args.bench is not None:
        some = [s.split(":") for s in args.bench or ["nyx1-q5i.gguf::","nyx1-q5i.gguf:dflash2:7"]]
        bench([(m,h or None,int(n) if n else None) for m,h,n in some],args.out,args.extra.split())
    else:
        talk,past = Talk(eyes=(HOME/"nyx1-eyes.gguf").exists()),[]
        while True:
            try:
                line = input("\nyou  ").strip()
            except (EOFError,KeyboardInterrupt):
                break
            if not line:
                break
            past.append(dict(role="user",content=line))
            print("nyx  ",end="")
            text = ""
            for part in talk.say(past,most=1500,temperature=.6):
                text += part
                print(part,end="",flush=True)
            past.append(dict(role="assistant",content=text))
            print(f"\n     {talk.last['rate']:.0f} tokens a second, first word in {talk.last['first']*1000:.0f} ms")
