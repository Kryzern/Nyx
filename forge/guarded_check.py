"""Exercise stale-target recovery with a real browser and no host mouse events."""
import io
import json
import random
import time

from PIL import Image
from playwright.sync_api import sync_playwright
import torch

from attention import WORK
from fast_ground import Grounder


FIXTURE = """<!doctype html>
<style>
body{background:#f3f5f9;color:#172234;font:19px sans-serif;margin:70px 120px}
section{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}
button{background:white;color:inherit;padding:32px 0;border:1px solid #99aec5;
       border-radius:9px;font:inherit}
dialog{padding:45px}dialog::backdrop{background:#111827aa}
</style>
<h1>Workspace settings</h1>
<p>Select a category</p>
<section></section><output></output><dialog>Settings are locked.</dialog>
<script>(()=>{
const buttons=document.querySelector('section');
window.render=labels=>{
  buttons.replaceChildren();
  for (const label of labels) {
    const b=document.createElement('button');
    b.textContent=label;
    buttons.appendChild(b);
  }
};
buttons.addEventListener('click',event=>{
  if (event.isTrusted && event.target.matches('button'))
    document.querySelector('output').textContent+='Opened: '+event.target.textContent;
});
})();</script>"""


def guarded(page, grounder, label, interrupt, trace, fast):
    """Re-observe on a changed page. A verifier can veto a proposal, never redirect it."""
    for attempt in range(2):
        raw = page.screenshot()
        proposal = grounder.propose(Image.open(io.BytesIO(raw)),label,fast=fast)
        trace.append(proposal)
        if attempt==0:
            interrupt()
        if raw != page.screenshot():
            proposal["veto"] = "changed"
            if page.get_by_role("dialog").count():
                return "blocked"
            continue
        if not proposal["pixel"]:
            return "abstained"
        x,y = proposal["pixel"]
        if not page.evaluate("""([x,y,goal])=>{
            const hit=document.elementFromPoint(x,y)?.closest('button');
            const matches=[...document.querySelectorAll('button')].filter(
                b=>b.innerText===goal && !b.disabled && b.checkVisibility());
            return !document.querySelector('dialog[open]') &&
                   matches.length===1 && hit===matches[0];
        }""", [x,y,label]):
            return "refused"
        page.mouse.click(x,y)
        return "clicked"
    return "stale"


def check(page, model, index, case, fast):
    labels = ["Appearance","Notifications","Network","Privacy","Storage","Keyboard",
              "Display","Language","Audio"]
    target = labels[index]
    random.Random(882+index).shuffle(labels)
    if case=="missing":
        labels[labels.index(target)] = "Updates"
    if case=="ambiguous":
        labels[(labels.index(target)+1)%len(labels)] = target
    page.set_content(FIXTURE)
    page.evaluate("names=>render(names)",labels)
    if page.get_by_role("button").all_inner_texts()!=labels:
        raise RuntimeError("Browser fixture did not render the expected controls")

    def interrupt():
        if case=="moved":
            page.evaluate("names=>render(names)",labels[3:]+labels[:3])
        elif case=="blocked":
            page.evaluate("document.querySelector('dialog').showModal()")
        elif case=="removed":
            page.evaluate("names=>render(names)",[v for v in labels if v!=target])

    trace = []
    status = guarded(page,model,target,interrupt,trace,fast)
    if case in ("moved","removed","blocked") and trace[0].get("veto")!="changed":
        raise RuntimeError("Expected a real layout change")
    outcome = page.locator("output").inner_text()
    positive = case in ("static","moved")
    expected = "Opened: "+target if positive else ""
    return dict(case=case,goal=target,status=status,outcome=outcome,passed=outcome==expected,
                wrong_click=bool(outcome) and outcome!=expected,trace=trace)


if __name__=="__main__":
    torch.set_num_threads(3)
    model = Grounder()
    folder = WORK/("guarded-"+str(time.time_ns()))
    folder.mkdir()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome",headless=True)
        page = browser.new_page(viewport=dict(width=1344,height=768),offline=True)
        for fast in (True,False):
            policy = "fusion" if fast else "default"
            for case in ("static","moved","blocked","removed","missing","ambiguous"):
                results = [check(page,model,i,case,fast) for i in range(9)]
                print(policy,case,sum(r["passed"] for r in results),"/ 9, wrong clicks",
                      sum(r["wrong_click"] for r in results),flush=True)
                (folder/f"{policy}-{case}.json").write_text(json.dumps(results,indent=2))
                page.screenshot(path=str(folder/f"{policy}-{case}.png"))
        browser.close()
    print(folder)
