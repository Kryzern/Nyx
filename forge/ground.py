"""Bounded Windows grounding experiment. Runs on a pre-staged, isolated Colab VM."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import random
import re
import time
from zipfile import ZipFile

from PIL import Image
import torch

from holo import DEPTHS, REVISION, Holo
from pointer import Pointers, inside, objective, points
from windows_data import ATLAS, box


ROOT = Path(".")
BATCH = 12
SEED = 80931


def atomic(path, data):
    path = Path(path)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(path)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def dataset(archive):
    parts = defaultdict(list)
    names = {Path(info.filename).name: info for info in archive.infolist()
             if info.filename.lower().endswith(".png") and info.file_size < 48 << 20}
    source = json.loads(Path("atlas/desktop_domain/windows_splited.json").read_bytes())
    rng = random.Random(SEED)
    rng.shuffle(source)
    seen, held = set(), set()
    for row in source:
        name = row["img_filename"]
        info = names.get(name)
        if not info or (info.CRC, info.file_size) in seen:
            continue
        group = re.split(r"_(?:before|after|sub\d+)", name, maxsplit=1)[0]
        # Neighbouring frames and crops in the same ten-minute window stay together.
        block = group[:12] if re.fullmatch(r"\d{8}_\d{6}", group) else group
        bucket = int(digest(block.encode())[:8], 16) % 20
        part = "dev" if bucket == 0 else "test" if bucket == 1 else "train"
        if part != "train" and (group in held or len(parts[part]) >= 384):
            continue
        unique = defaultdict(set)
        for e in row["elements"]:
            label = " ".join((e["instruction"] or "").split())
            if not label or len(label) > 180 or "<|" in label:
                continue
            try:
                target = box(e["bbox"])
            except (TypeError, ValueError):
                continue
            unique[label.casefold()].add(tuple(target))
        choices = [(name, label, next(iter(b))) for label, b in unique.items() if len(b) == 1]
        if choices:
            seen.add((info.CRC, info.file_size))
            if part != "train":
                held.add(group)
            rng.shuffle(choices)
            parts[part].extend(choices[:4 if part == "train" else 1])
    if min(len(parts[p]) for p in ("dev", "test")) < 128 or len(parts["train"]) < 5000:
        raise ValueError("Not enough disjoint Windows samples")
    rng.shuffle(parts["train"])
    return parts, names


def batches(archive, names, rows, size=BATCH):
    def read(record):
        name, _, _ = record
        with Image.open(io.BytesIO(archive.read(names[name]))) as im:
            if im.width * im.height > 24_000_000:
                raise ValueError("Oversized screenshot")
            # Common grid; all reference boxes remain in normalized coordinates.
            return im.convert("RGB").resize((768, 448), Image.Resampling.BILINEAR)

    with ThreadPoolExecutor(max_workers=5) as pool:
        for i in range(0, len(rows), size):
            chunk = rows[i:i+size]
            images = list(pool.map(read, chunk))
            yield images, [r[1] for r in chunk], torch.tensor([r[2] for r in chunk], device="cuda")


class Experiment:
    def __init__(self):
        self.start = float(Path("start").read_text())
        self.deadline = self.start + 8.65 * 3600
        self.state = dict(run_id=Path("run_id").read_text(), start=self.start, deadline=self.deadline,
                          model=REVISION, data=ATLAS, depth=list(DEPTHS), seed=SEED, samples=0,
                          status="running", checks=[], files={})
        self.best = -1

    def publish(self, phase, **fields):
        self.state.update(fields, phase=phase, ts=time.time())
        atomic("ground.json", json.dumps(self.state, allow_nan=False).encode())
        print(phase, self.state["samples"], round(time.time()-self.start), flush=True)

    def save(self, name, data):
        atomic(name, data)
        self.state["files"][name] = digest(data)

    def checkpoint(self, scores):
        payload = io.BytesIO()
        torch.save(dict(weights=self.head.state_dict(), samples=self.state["samples"],
                        scores=scores, depth=DEPTHS, model=REVISION, data=ATLAS), payload)
        self.save("latest.pt", payload.getvalue())
        if max(scores) > self.best:
            self.best = max(scores)
            self.save("best.pt", payload.getvalue())
            self.state.update(best_step=self.state["samples"], best_scores=scores)

    def check_time(self, reserve=0):
        if time.time() >= self.deadline-reserve or Path("STOP").exists():
            raise TimeoutError("Remote training cutoff")

    def baseline(self, rows, split):
        results = []
        for images, labels, boxes in batches(self.archive, self.names, rows):
            self.check_time()
            xy, _ = self.model.generate(self.model.inputs(images, labels))
            for p, b in zip(xy, boxes.tolist()):
                results.append(dict(xy=p, box=b, hit=p is not None and
                                    b[0] <= p[0] < b[2] and b[1] <= p[1] < b[3]))
            self.publish("Holo generation / "+split, evaluated=len(results))
        self.save(split+"_base.json", json.dumps(results).encode())
        return sum(r["hit"] for r in results)/len(results)

    @torch.no_grad()
    def evaluate(self, rows, split, record=False):
        hits, outcomes = [], []
        for images, labels, boxes in batches(self.archive, self.names, rows):
            self.check_time()
            x, grid = self.model.features(self.model.inputs(images, labels))
            logits, shifts = self.head(x)
            xy = points(logits, shifts, grid)
            hits.append(inside(xy, boxes))
            if record:
                confidence = logits.softmax(-1).amax(-1)
                outcomes.extend(torch.cat([xy, confidence[..., None]], -1).transpose(0, 1).tolist())
        if record:
            self.save(split+"_pred.json", json.dumps(outcomes).encode())
        return torch.cat(hits, 1).float().mean(-1).tolist()

    def train(self, train, dev, teacher=None, student=None):
        distill = teacher is not None
        opt = torch.optim.AdamW(self.head.parameters(), lr=0.00015 if distill else 0.0006,
                                weight_decay=0 if distill else .01)
        phase = "Peak teacher distillation" if distill else "Eight frozen backbone probes"
        limit = min(len(train), 24000 if distill else len(train))
        next_check = 3000 if distill else 600
        last_report = 0
        stale, high = 0, self.best
        for i, (images, labels, boxes) in enumerate(batches(self.archive, self.names, train[:limit])):
            self.check_time()
            if time.time() > self.deadline-1200:
                break
            x, grid = self.model.features(self.model.inputs(images, labels))
            loss = objective(*self.head(x), grid, boxes, teacher, student)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.head.parameters(), 2., error_if_nonfinite=True)
            opt.step()
            self.state["samples"] += len(labels)
            if time.time()-last_report > 30:
                self.publish(phase, loss=loss.item(), peak_gib=torch.cuda.max_memory_allocated()/2**30)
                last_report = time.time()
            count = (i+1)*BATCH
            if count >= next_check or count >= limit:
                scores = self.evaluate(dev, "dev")
                self.state["checks"].append(dict(samples=self.state["samples"], scores=scores))
                if distill:
                    if scores[student] > high:
                        self.best = -1
                    else:
                        self.best = max(scores)
                self.checkpoint(scores)
                metric = scores[student] if distill else max(scores)
                stale = 0 if metric > high else stale+1
                high = max(high, metric)
                self.publish(phase, scores=scores)
                if stale >= 5:
                    break
                next_check = count + (3000 if distill else min(12000, max(1800, count)))

    def restore(self):
        ck = torch.load("best.pt", weights_only=True, map_location="cpu")
        self.head.load_state_dict(ck["weights"])
        return ck["scores"]

    def run(self):
        torch.manual_seed(SEED)
        torch.set_float32_matmul_precision("high")
        self.publish("Loading Holo3.1-4B")
        self.model, self.head = Holo(), Pointers().cuda()
        sample = Path("sample")
        rows = [json.loads(r) for r in (sample/"grounding.jsonl").read_text().splitlines()]
        dev = [r for r in rows if r["split"] == "dev"][:48]
        total = 0
        for i in range(0, len(dev), BATCH):
            batch = dev[i:i+BATCH]
            ims = [Image.open(sample/r["image"]).resize((768,448)) for r in batch]
            inp = self.model.inputs(ims, [r["instruction"] for r in batch])
            coords, _ = self.model.generate(inp)
            total += sum(p is not None and bool(inside(torch.tensor(p), torch.tensor(r["bbox"])))
                         for p,r in zip(coords,batch))
            x, grid = self.model.features(inp)
            value = objective(*self.head(x), grid, torch.tensor([r["bbox"] for r in batch], device="cuda"))
            value.backward()
            torch.nn.utils.clip_grad_norm_(self.head.parameters(), 1., error_if_nonfinite=True)
            self.head.zero_grad(set_to_none=True)
            self.publish("Sanity check", sanity_hits=total, sanity_n=i+len(batch))
        if total < 5:
            raise ValueError("Check prompt, coordinates and model loading")
        while not Path("images.zip").exists():
            self.check_time()
            if time.time() > self.start + 5100:
                raise TimeoutError("Archive staging timeout")
            self.publish("Waiting for OS-Atlas ZIP")
            time.sleep(20)
        self.publish("Filtering Windows splits")
        with ZipFile("images.zip") as self.archive:
            data, self.names = dataset(self.archive)
            dev, test = data["dev"], data["test"]
            self.save("splits.json", json.dumps(dict(dev=dev, test=test)).encode())
            self.publish("Prepared Windows data", counts={k:len(v) for k,v in data.items()})
            self.state["dev_base"] = self.baseline(dev, "dev")
            self.state["test_base"] = self.baseline(test, "test")
            self.train(data["train"], dev)
            scores = self.restore()
            teacher = scores.index(max(scores))
            student = next((i for i,s in enumerate(scores) if s >= .90*max(scores)), teacher)
            self.publish("Selecting depth on development set", teacher=DEPTHS[teacher], fast=DEPTHS[student])
            if teacher > student and scores[teacher] > self.state["dev_base"] and time.time() < self.deadline-1800:
                self.best = scores[student]
                self.train(data["train"], dev, teacher, student)
                self.restore()
            final = self.evaluate(test, "test", record=True)
            self.publish("Finished Windows evaluation", test_scores=final, status="complete")


if __name__ == "__main__":
    run = Experiment()
    try:
        run.run()
    except Exception as exc:
        run.publish("Grounding interrupted", status="failed", error=type(exc).__name__)
        raise
