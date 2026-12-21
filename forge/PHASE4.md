# Phase 4: high-resolution LoRA pilot

This is a training experiment, not a live action policy. No script here
requests or terminates a GPU. The pilot and its local preflight are separate.
Do not mistake the two-step smoke loss for a validation result.

## Local preparation

From the repository root in the Forge CUDA environment:

```powershell
python -B -u forge/phase4_check.py
python -B -u forge/phase4_pack.py
python -B -m unittest discover -s tests -p 'test_forge_*.py'
```

The trainer verifies the Phase 3 checkpoint, manifest, Holo revision and
resolution. Only 84 rank-32 adapters (alpha 64) in layers 1-24 and three
pointer heads are trainable. DeltaNet QKV/output, full attention Q/K/V/output
and MLP down projections receive adapters. The vision encoder and all base
weights stay frozen. A single training group contains four labels for one
screen. `--microbatch 1` accumulates four backwards before an optimizer step;
`--microbatch 4` also shares a single image encoding across those labels.

The optional teacher generates points with adapters disabled every fourth
group by default. Only student misses for which the teacher lands inside
the training box get an extra point loss. This is point supervision, not
full-logit distillation. Set `--teacher-every 0` for a matched control.
No model-selection access to OS-Atlas test or ScreenSpot images is packaged.
The pilot reuses the Phase 3 training pool; gains are not evidence of new-data
generalization. Select on development only, then evaluate locally on the
original held-outs before considering promotion.

## Assigned runtime only

1. Confirm the existing VM, available VRAM, disk and billing. Upload only
   `results/nyx_phase4/pilot.zip` to `/content/pilot.zip`. Before extraction
   compare its full SHA-256 against **local** `results/nyx_phase4/bundle.json`.
   Unpack into a fresh `/content/nyx4` directory, never over an existing job.
2. Use an isolated Python environment with a CUDA PyTorch build matching the
   VM. The Windows preflight used PyTorch 2.10.0+cu128, Transformers 5.3.0,
   accelerate 1.16.0, Pillow 12.1.1, requests and flash-linear-attention
   0.6.1. Keep Transformers pinned: Q/K hooks depend on this implementation.
   Install compatible Linux GPU wheels, not Windows Triton. Download the
   safetensors and processor for `Hcompany/Holo-3.1-4B` at `holo.REVISION`
   into `/content/nyx4/results/holo_processor`. Do not upload local HF caches.
3. Run `python -B -u forge/phase4_check.py` there first. Confirm forward
   parity, finite adapter/head gradients, teacher isolation and restore.
   Only after confirming the budget, launch from `/content/nyx4`:

```sh
timeout --kill-after=30s 110m python -B -u forge/phase4.py \
  --steps 500 --microbatch 4 --minutes 105 --teacher-every 4
```

This caps the pilot at 2,000 label presentations and checks the 384-example
development set twice. The deadline includes validation from trainer start,
not setup, uploads, preflight or release. It is **not** a billing cap.
The selected snapshot contains only heads and adapters. The latest snapshot
also contains AdamW state. To pause, place `PAUSE` in the run directory.
Rename that marker before resuming with the same options and `--resume RUN_ID`.
The deadline is relative to the original start even on resume.

## Forge telemetry and recovery

Read the run ID from `/content/nyx4/results/nyx_phase4/current.json` and
start the mirror locally using the assigned session name:

```powershell
python -B -u forge/phase4_sync.py RUN_ID --session SESSION
```

`GET /api/phase4` or `phase4` in `/api/status` and `/api/ground` provides
the preflight, bundle metadata and Phase 3-style run progress. `idle`
with `preflight.status=passed` means ready, not training. `teacher_labels`
counts queries, `corrections` counts accepted targets. `results.dev`
is the best development result, relative to Phase 3. No HTML is modified.
`checkpoints` describes remote snapshots; `verified.checkpoints` describes
local hash matches. A timeout or missing mirror is not proof of VM release.
Before releasing a VM, verify terminal status, matching run IDs and hashes,
local development traces and absence of other work. Confirm billing afterward.

## Phase 4B continuation

Phase 4B uses the selected Phase 4 adapter and heads as its initial weights
and its frozen reference. The optimizer starts fresh. On the existing VM,
`groundcua.py` stages up to 320 screens from the pinned MIT-labelled
`ServiceNow/GroundCUA` snapshot, checking the annotation/image pairing,
resolution, boxes and uniqueness. These groups replace already-seen OS-Atlas
screens first. The selected training order, image hashes and additional labels
are recorded in the run's `mixture.json`. The adapter training pool is not
application-disjoint from public benchmarks. No benchmark labels are used for
training or for filtering teacher outputs.

`phase4b.py --deadline UNIX_SECONDS` takes an absolute training deadline.
It retains the four-label shared-vision microbatch and averages gradients over
eight screens per step (four for the last partial update). Both learning rates
decay by cosine to 10% of their initial values. Gradient clipping applies once
per optimizer step. Only reference hits receive preservation KL and offset
loss. On alternating screens with at least one reference miss, the original
generative teacher is queried; its point loss applies only to current misses
where generation hits the labeled box. Changes are bundled, not an ablation.

Development checks occur at steps 78, 156, 234 and 313. Two checks without
improving on the best dev score including the parent trigger an early stop.
`checks[].baseline` is the original Phase 3 reference; `previous_dev` is
the Phase 4 parent. `planned_total` distinguishes early completion from a
full pass. A selected candidate is not automatically deployed.

Use only one `phase4b_handoff.py` process, **instead of** `phase4_sync.py`.
Pass the exact run ID, `--session` alias and `--until` Unix timestamp. The
optional `--release-endpoint` requires explicit approval for that assignment.
It checks the alias mapping, full file inventory, development scores, run
identity, three idle samples and `HOLD` markers before issuing a stop. A
deadline or failed verification does not release a VM; watch for exceptions.
`release.json` distinguishes a requested stop from confirmed zero billing.

On the local evaluation machine, stage `screenspot_pro.py`, run
`phase4b_eval.py --baseline` for the parent, then `phase4b_eval.py` for the
verified continuation after selection. The merge folds each `2 * B @ A`
into the projection in FP32 and casts back to BF16 in memory, leaving all
source files untouched. Both models use 1344x768 inputs, not native resolution.
ScreenSpot-Pro covers the complete pinned English set, with a single
off-screen annotation edge clipped to the visible image. The metric uses
the project's half-open target boxes. This is a local comparison, not an
official leaderboard submission. Timings use 32 single-image proposals
after three warmups and exclude desktop capture, safety checks and dispatch.
Forge `GET /api/phase4` includes `baseline_merged`, `merged`, `artifacts`
and `release` when available. `merged.complete` marks all three benchmarks
finished; `merged.results` compares like-for-like merged weights.
