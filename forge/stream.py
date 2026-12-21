"""One-frame GPU inference for Motor A. Only returns proposals; never sends input."""
import argparse
import json
from pathlib import Path
import statistics
import time

import torch

from motor import H, W, Motor, atomic, batch, decode


class Stream:
    """Fixed-size CUDA graph. Call reset on every goal, focus or scene discontinuity."""
    @torch.inference_mode()
    def __init__(self, model):
        self.model = model.eval()
        self.rgb = torch.zeros((1, 1, H, W, 3), device="cuda")
        self.goal = torch.zeros((1, 3), device="cuda")
        self.graph = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.autocast("cuda", dtype=torch.bfloat16):
            self.memory = torch.zeros_like(model.encode(self.rgb, self.goal))
            for _ in range(12):
                self._advance()
            with torch.cuda.graph(self.graph, stream=s):
                self.output = self._advance()
        torch.cuda.current_stream().wait_stream(s)
        self.count = 0

    def _advance(self):
        x = self.model.encode(self.rgb, self.goal)
        self.memory.copy_(self.model.update(x, self.memory))
        return decode(self.model.readout(self.memory))

    @torch.inference_mode()
    def reset(self, goal):
        self.memory.zero_()
        self.goal.copy_(goal)
        self.count = 0

    @torch.inference_mode()
    def push(self, frame):
        """GPU RGB float [0,1]; output tensors are overwritten by the next call."""
        self.rgb[0, 0].copy_(frame)
        self.graph.replay()
        self.count += 1
        return self.output


@torch.inference_mode()
def benchmark(folder):
    ck = torch.load(folder / "best.pt", weights_only=True, map_location="cpu")
    model = Motor()
    model.load_state_dict(ck["model"])
    model.to("cuda", memory_format=torch.channels_last).eval()
    stream = Stream(model)
    torch.manual_seed(55381)
    x, goal, truth, valid = batch(128, 8, challenge=True, identity=ck["run"].get("identity", False))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ref_xy, ref_act = decode(model(x, goal))
    times, points, actions = [], [], []
    for i in range(len(x)):
        stream.reset(goal[i])
        for frame in x[i]:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            xy, act = stream.push(frame)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)
        points.append(xy.clone())
        actions.append(act.clone())
    xy, act = torch.cat(points), torch.cat(actions)
    if not torch.isfinite(xy).all():
        raise ValueError("Non-finite output")
    ok = valid & act & ((xy - truth).norm(dim=1) <= 5)
    ref_ok = valid & ref_act & ((ref_xy - truth).norm(dim=1) <= 5)
    measured = sorted(times[24:])
    result = dict(step=ck["run"]["step"], measured=len(measured), p50_ms=statistics.median(measured),
                  p95_ms=measured[949], hit=ok.sum().item() / valid.sum().item(),
                  action_disagreements=(act != ref_act).sum().item(),
                  outcome_disagreements=(ok != ref_ok).sum().item(), clips=len(x))
    atomic(folder / "stream.json", json.dumps(result).encode())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.35)
    print(benchmark(args.folder))
