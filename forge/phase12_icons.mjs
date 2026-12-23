// Pictures drawn program windows offline (no scripts, no network) and writes where each button landed.
// Usage: node phase12_icons.mjs <headless shell> <pages.jsonl> <folder for pictures> <boxes.jsonl>
import {spawn} from "node:child_process";
import {createReadStream, createWriteStream, mkdtempSync, rmSync, writeFileSync} from "node:fs";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {createInterface} from "node:readline";

const [shell, input, folder, output] = process.argv.slice(2);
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
      await send("Emulation.setDeviceMetricsOverride", {width: row.size[0], height: row.size[1], deviceScaleFactor: row.scale, mobile: false}, s);
      const {frameTree} = await send("Page.getFrameTree", {}, s);
      await send("Page.setDocumentContent", {frameId: frameTree.frame.id, html: row.html}, s);
      const {result} = await send("Runtime.evaluate", {awaitPromise: true, returnByValue: true, expression:
        `Promise.all([...document.images].map(i => i.decode().then(() => 1, () => 0))).then(ok => [...document.querySelectorAll("[data-n]")].map((e, k) => {
          const r = e.getBoundingClientRect(), top = document.elementFromPoint((r.left + r.right) / 2, (r.top + r.bottom) / 2);
          return [ok[k] && top && e.contains(top) ? +e.dataset.n : -1, [r.left, r.top, r.right, r.bottom]]; }))`}, s);
      const shot = await send("Page.captureScreenshot", {format: "png", optimizeForSpeed: true}, s);
      writeFileSync(join(folder, row.key + ".png"), Buffer.from(shot.data, "base64"));
      out.write(JSON.stringify({key: row.key, boxes: result.value}) + "\n");
    } catch (e) { failed++; if (failed < 4) console.log("FAILED", row.key, e.message.slice(0, 200)); }
    if (++done % 200 === 0) console.log("RENDERED", done);
  }
}
await Promise.all(Array.from({length: 4}, worker));
await new Promise(ok => out.end(ok));
console.log("DONE", done, "failed", failed);
await send("Browser.close").catch(() => {});
await new Promise(ok => child.exitCode === null ? child.on("exit", ok) : ok());
rmSync(profile, {recursive: true, force: true, maxRetries: 5, retryDelay: 200});
process.exit(0);
