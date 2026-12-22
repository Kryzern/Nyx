// Full control boxes for MolmoPoint-GUISyn. Its labels often box only an icon inside a button.
// Renders each page's own HTML offline (no scripts, no network) and climbs from the labelled element
// to the control around it. Usage: node phase10_boxes.mjs <headless shell> <rows.jsonl> <boxes.jsonl>
import {spawn} from "node:child_process";
import {createReadStream, createWriteStream, mkdtempSync, rmSync} from "node:fs";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {createInterface} from "node:readline";

const [shell, input, output] = process.argv.slice(2);
const profile = mkdtempSync(join(tmpdir(), "boxes-"));
const child = spawn(shell, ["--headless", "--remote-debugging-port=0", "--disable-gpu", "--hide-scrollbars",
  "--proxy-server=127.0.0.1:9", "--host-resolver-rules=MAP * ~NOTFOUND", "--force-device-scale-factor=1",
  `--user-data-dir=${profile}`, "about:blank"], {stdio: ["ignore", "ignore", "pipe"], windowsHide: true});
const url = await new Promise((ok, no) => {
  let text = "";
  child.stderr.on("data", d => { const m = (text += d).match(/ws:\/\/\S+/); if (m) ok(m[0]); });
  child.on("exit", () => no(Error("browser closed: " + text)));
});
const ws = new WebSocket(url);
await new Promise(ok => ws.onopen = ok);
let next = 0;
const waiting = new Map();
ws.onmessage = e => {
  const m = JSON.parse(e.data);
  if (m.id) { const [ok, no] = waiting.get(m.id); waiting.delete(m.id); m.error ? no(Error(m.error.message)) : ok(m.result); }
};
const send = (method, params = {}, sessionId) => new Promise((ok, no) => {
  const id = ++next;
  waiting.set(id, [ok, no]);
  setTimeout(() => { if (waiting.delete(id)) no(Error("timeout " + method)); }, 20000);
  ws.send(JSON.stringify({id, method, params, sessionId}));
});

function find(marks) {
  const W = innerWidth, H = innerHeight;
  const rect = e => { const r = e.getBoundingClientRect(); return [r.left, r.top, r.right, r.bottom]; };
  const near = (r, m) => Math.abs((r[0] + r[2]) / 2 - m.x) <= 4 && Math.abs((r[1] + r[3]) / 2 - m.y) <= 4
    && Math.abs(r[2] - r[0] - m.w) <= 6 && Math.abs(r[3] - r[1] - m.h) <= 6;
  const has = (r, m) => m.x > r[0] && m.x < r[2] && m.y > r[1] && m.y < r[3];
  const words = /(^|[-_ ])(btn|button|tab|item|link|tool|chip|action|control|toggle|option)s?($|[-_ ])/i;
  const control = e => /^(BUTTON|A|INPUT|SELECT|LABEL|SUMMARY)$/.test(e.tagName) || getComputedStyle(e).cursor === "pointer"
    || /^(button|tab|menuitem|link|option)$/.test(e.getAttribute("role") || "") || words.test(e.getAttribute("class") || "");
  return marks.map(m => {
    const stack = document.elementsFromPoint(m.x, m.y);
    let from = null, box = null;
    for (const e of stack) {
      if (near(rect(e), m)) { from = e; box = rect(e); break; }
      for (const t of e.childNodes) if (t.nodeType === 3) {          // Some labels box the bare words.
        const range = document.createRange(); range.selectNodeContents(t);
        if (near(rect(range), m)) { from = e; box = rect(range); break; }
      }
      if (from) break;
    }
    if (!from) return null;                                           // Laid out differently here
    const top = stack[0];
    if (!(top === from || from.contains(top) || top.contains(from))) return null;   // Covered by something
    let best = box, wide = false;
    for (let e = from; e && e !== document.body; e = e.parentElement) {
      const r = rect(e), w = r[2] - r[0], h = r[3] - r[1];
      if (w > 420 || h > 110 || w * h > .025 * W * H) break;
      if (marks.some(o => o !== m && has(r, o) && !has(box, o))) break;             // Holds another target
      if (control(e) && r[0] <= box[0] + 2 && r[1] <= box[1] + 2 && r[2] >= box[2] - 2 && r[3] >= box[3] - 2) { best = r; wide = true; }
    }
    return [...best.map(v => Math.round(v)), wide ? 1 : 0];
  });
}

const out = createWriteStream(output);
let done = 0, failed = 0;
const lines = createInterface({input: createReadStream(input)})[Symbol.asyncIterator]();
async function worker() {
  const {targetId} = await send("Target.createTarget", {url: "about:blank"});
  const {sessionId: s} = await send("Target.attachToTarget", {targetId, flatten: true});
  await send("Page.enable", {}, s);
  await send("Emulation.setScriptExecutionDisabled", {value: true}, s);
  for (let line; !(line = await lines.next()).done;) {
    const row = JSON.parse(line.value);
    try {
      await send("Emulation.setDeviceMetricsOverride", {width: row.size[0], height: row.size[1], deviceScaleFactor: 1, mobile: false}, s);
      const {frameTree} = await send("Page.getFrameTree", {}, s);
      await send("Page.setDocumentContent", {frameId: frameTree.frame.id, html: row.html}, s);
      const {result, exceptionDetails} = await send("Runtime.evaluate",
        {expression: `(${find})(${JSON.stringify(row.marks)})`, returnByValue: true}, s);
      if (exceptionDetails) throw Error(exceptionDetails.exception?.description || "page error");
      out.write(JSON.stringify({key: row.key, boxes: result.value}) + "\n");
    } catch (e) { failed++; if (failed < 4) console.log("FAILED", row.key, e.message.slice(0, 200)); }
    if (++done % 500 === 0) console.log("RENDERED", done);
  }
}
await Promise.all(Array.from({length: 4}, worker));
await new Promise(ok => out.end(ok));
console.log("DONE", done, "failed", failed);
await send("Browser.close").catch(() => {});
await new Promise(ok => child.exitCode === null ? child.on("exit", ok) : ok());
rmSync(profile, {recursive: true, force: true, maxRetries: 5, retryDelay: 200});
process.exit(0);
