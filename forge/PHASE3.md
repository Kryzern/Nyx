# Phase 3: local region training

## Monitor integration

Read `GET /api/phase3` on the local Forge server. The same object is available
under `phase3` in `/api/status` and `/api/ground`. Poll one endpoint every
5-10 seconds. There are no training controls on the server. Phase 3 never
uses Colab; the original `ground` and Motor A statuses describe other runs.

- `status`: `idle`, `staging`, `running`, `paused`, `failed` or `complete`.
  During staging use `stage.screens` and `stage.total`. Other fields can be
  absent before the trainer starts. On failure show `error` if present.
- `run_id`, `start`, `ts`, `now`, `end`: run identity and Unix timestamps in
  seconds. `stale` flags an active producer silent for over 90 seconds; do not
  display stale GPU readings as current. GPU readings on completed runs
  are historical.
- `phase` is the operation in progress. `samples / total` counts labels, not
  optimizer steps. Each `step` uses one screenshot with four different
  instructions. A full sample count is **not** completion: validation and
  the two final evaluations still run. Show `evaluated / eval_total` during
  evaluation.
- `train_seconds`, `samples_per_s`, `train_eta_s` cover optimizer batches,
  including image loading and feature extraction, excluding validation and
  checkpoint overhead. ETA is null outside training. `history` is a sampled
  array of `ts, step, samples, loss, samples_per_s`, not every batch.
- `device`, `size` (width, height), `gpu` (optional `util_pct`, `used_mib`,
  `total_mib`, `temperature_c`, `power_w`), `peak_gib` (PyTorch allocation).
- `checkpoints.latest` and `.best`, when present, contain `step`, `samples`,
  `file`, `sha256`. The most recent snapshot may lag the live sample count.
- `checks` holds development results. `results.dev`, `.test` (OS-Atlas Windows)
  and `.screenspot` (ScreenSpot v2 Windows) appear as each split finishes.
  Each has `step`, `n`, `hits`, `baseline`, `wins`, `losses`. Compare
  `hits/n` against `baseline/n` (previous 1344x768 fused pointer, not
  generative Holo). `wins` and `losses` are paired changes. The run selects
  the highest dev hit count, preferring the earlier checkpoint on ties.
  During evaluation `results.dev` may reflect the most recent check;
  use the step on each report. Missing scores are unknown, not zero.

## Reproduction and recovery

Use the existing Phase 2 local model, verified checkpoints, baseline JSONL
predictions and benchmark images described in `README.md`. From the repo root:

```powershell
$python = 'F:\dexter\src\server\.venv\Scripts\python.exe'
# Only for initial staging; skips are not needed on later runs.
& $python -B -u forge/region_data.py
& $python -B -u forge/region_train.py
```

The dataset is pinned. The sampler takes the first 2,500 eligible unique
screens in archive order, excluding original evaluation time buckets and
identical RGB evaluation images. It shuffles the groups with a fixed seed.
This is a bounded sample, not an application-disjoint benchmark. The old
backbone and head checkpoints are read-only. Gradients update the L20/L24
pointer heads and the spatial head. Each cell's target probability is its
fraction of the annotated rectangle; the offset targets the center of the
cell/box intersection. The image encoder runs once per screen, not once
per instruction. The decoder still processes four prompts. The trainer
checks exact output parity with unshared vision on two groups at startup.

`results/nyx_region/current.json` points at a run directory. Keep one worker
active. Place `PAUSE` inside that run directory for a cooperative stop. Rename
the marker before restarting with `forge/region_train.py --resume RUN_ID`.
Each process has a three-hour time limit. On interruption, the checkpoint
index identifies the last saved optimizer + model state, checked against its
SHA-256, run ID and dataset manifest. Evaluation restarts from a complete
checkpoint. Final results do not automatically change desktop behavior.
