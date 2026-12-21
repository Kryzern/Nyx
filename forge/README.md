# Nyx Forge

Open [the local monitor](http://127.0.0.1:8765/). It is read-only. Refresh the
page once if it was open during setup. The selected run is the newest one by
default. Local results can trail the remote step: the UI labels both steps.

## Local Windows follow-up

The A100 run is complete, verified and released. The follow-up ran entirely
on the RTX 5070 Ti. The **default** offline proposal uses higher-resolution
Holo generation. The experimental `--fast` option uses a single forward pass
through layer 24. Both output image-local pixels, not input events:

```powershell
python forge/fast_ground.py --image "C:\path\screen.png" --target "Search"
python forge/fast_ground.py --image "C:\path\screen.png" --target "Search" --fast
```

Requires the local Holo snapshot in `results/holo_processor`, the verified
Stage 2 mirror, and the locally trained `results/nyx_attention/attention.pt`
and `policy.json`. Do not point this at untrusted model files. This is a
research CLI, not a change to the shipping desktop agent.

Same machine, prompt and Windows cases; each hit is one point inside a
reference rectangle. Accuracy runs used batches of four. No abstention
credit. The external set is the full `data_source=windows` slice of
ScreenSpot v2 desktop, not ScreenSpot Pro, OSWorld or an app success rate.

| Policy | OS-Atlas Windows test | ScreenSpot v2 Windows |
| --- | ---: | ---: |
| Holo generation, 768x448 | 162/384 | 130/159 |
| Holo generation, 1344x768 | 241/384 | 154/159 |
| L20 direct, 1344x768 | 198/384 | 135/159 |
| New attention-only head, 1344x768 | 166/384 | 143/159 |
| Fused L20 + L24 + attention, 1344x768 | 204/384 | 145/159 |

The bulk of the gain came from preserving visual detail. On OS-Atlas,
high-resolution generation corrected 92 low-resolution misses but lost
13 previous hits. The original A100 low-resolution result was 161/384,
not 162; use the matched local comparison. The original test results were
already known during development; the Windows benchmark is public and
Holo pretraining overlap is unknown. No SOTA claim.

Timing: first 35 OS-Atlas test items, first three excluded as warm-ups;
batch one, BF16 SDPA, model already loaded, includes resizing, processing
and GPU synchronization, excludes capture and input. Fused median/p95
271/304 ms vs 1122/1183 ms for full generation on the same high-resolution
inputs. These are not the earlier 768x448 forward-only timings. The
development gate required matching full generation while exiting early
at least 25% of the time. No threshold passed; the default skips the fast
pass rather than paying for two evaluations. Do not treat the uncalibrated
confidence as a probability that a click is safe.

### Reproduce locally

From the repo root, with the existing verified Stage 2 mirror, use Python
3.13, PyTorch 2.10.0+cu128, Transformers 5.3.0, accelerate 1.16.0 and Pillow
12.1.1. Use a separate clean results directory for a fresh experiment:
feature files and per-example JSONL predictions are resumable and must not
be reused after changing input data, checkpoint, prompt or inference code.
Use `huggingface_hub.snapshot_download` with `repo_id="OS-Copilot/ScreenSpot-v2"`,
`repo_type="dataset"`, `revision="5efbb1f1b5463a575f2eb7bc30fe29e49c15f93c"`,
`local_dir="results/screenspot_v2"` and `allow_patterns` limited to
`screenspot_desktop_v2.json` and `screenspotv2_image.zip`.

```powershell
python forge/windows_data.py --out results/atlas_attention --mib 192
python forge/atlas_replay.py
foreach ($split in 'train','calibrate','dev','test','screenspot') {
    python forge/attention.py $split --batch 6
}
python forge/spatial_head.py fit dev test screenspot
python forge/adaptive.py --batch 4
python forge/fast_ground.py --benchmark
python forge/guarded_check.py
python forge/board_policy.py
```

The attention experiment uses image-token keys and five prompt query rows
after RoPE at full-attention boundaries. It trains the small convolutional
readout on 1,909 examples and selects depth/epoch on 355 others, excluding
the Stage 2 held-out time groups. L24 tied L32 (104/355); the shallower
candidate won. Fusion averages spatial probability maps and uses local
probability-weighted offsets. `adaptive.py` also records the rejected
attention-only router, not the chosen operating point. Per-sample traces,
hashes, `fusion.json` and `policy.json` are in `results/nyx_attention`.
`guarded_check.py` uses offline Chrome only. Its exact-label veto, duplicate
check and frame comparison are harness protections, not model capabilities
or an atomic safety guarantee on the desktop. In the verified run
`guarded-1797848482491833000`, each policy opened 9/9 static and 9/9 moved
targets and made no clicks on 36 blocked, removed, absent or ambiguous
targets. An earlier broken fixture (`guarded-1797848356387676500`) failed
to render buttons after page reuse and is invalid; the corrected fixture
asserts the rendered labels and verifies the injected layout changes.
`board_policy.py` is a
separate, non-neural planner: it reads visible grid cells, sends arrow keys
and checks outcomes in the same seeded 2048 fixture. It scored 352 in 38
moves vs 108 for the constrained Holo policy. Not a multi-game benchmark.

## Stage 2: Windows grounding

The original experiment used the already assigned `nyx-a100` and a separate
`/content/nyx_ground` directory. The local mirror is `results/nyx_ground`.
The browser monitor and the release worker are **separate processes**.
The latter was launched with `--release-after-verified` for this run only.
It never requests a VM. A transport error triggers a retry, not allocation.
If a replacement is actually needed, use the live Chrome Colab UI, not `colab new`.
There is no unattended browser bot in this folder.

- `ground.json` reports the phase, number of training samples seen, disjoint
  development and test counts, and results at each block. `verified.json`
  lists local SHA-256 matches. `sync.log` records transfers. The 8.65-hour
  training cutoff and 8.75-hour outer process timeout count from staging, not
  from the first optimizer update. The time left over is for sync and release.
  These timers are not billing caps.
- `handoff.py` requires terminal success, verifies both weights and evaluation
  artifacts, recomputes every test score from recorded coordinates, checks
  the VM run ID and checkpoint hash and waits for an idle GPU before release.
  The original check incorrectly treated parked notebook GPU contexts as
  ongoing work. After manual verification the VM was released by the operator.
  `idle_gpu.py` now samples activity three times, declining to release if
  utilization, unknown GPU clients, live children, large or changing memory
  or other-kernel CPU activity suggest work. This is an offline-tested
  heuristic for a dedicated runtime only; it cannot prove no other work exists.
  A `HOLD` file in the local mirror prevents release while present. A failure,
  mismatched session, sleeping host, lost connection or incomplete mirror can
  prevent release. Check `release.json` and `colab usage` for billing status.
  Never launch a second release worker. To recover a stopped mirror, run
  `python forge/handoff.py <run_id>` without the release flag for sync only.
- `best.pt` and `latest.pt` contain the trained heads, **not** the pretrained
  model or optimizer state. They can be evaluated offline but are not exact
  training-resume snapshots. These are not live mouse controllers.
- `replay.py --wait-final` ran separately on the local computer. It
  waits for verified artifacts and measures true truncated decoder passes on
  the RTX 5070 Ti. Timings include the visual encoder, decoder, and pointer,
  excluding preprocessing and action dispatch. The 32 timing examples may
  overlap training; only the held-out Windows test is for accuracy.

### Reproduction

Use a fresh working directory with `holo.py`, `ground.py`, `windows_data.py`
and `pointer.py`. The A100 environment used PyTorch 2.14.1+cu130,
Transformers 5.24.1, accelerate 1.16.0 and huggingface_hub 1.33.0.
Download `Hcompany/Holo-3.1-4B` at `holo.REVISION` to `holo/`, with
safetensors and no custom code. Download `OS-Copilot/OS-Atlas-data` at
`windows_data.ATLAS` to `atlas/` (Windows files in `desktop_domain` only).
Concatenate `windows_image_aa`, `ab`, `ac`, `ad` in that order as
`images.zip`, without extracting files. Allow 170 GiB free for both copies
and weights. Run `python windows_data.py --out sample --mib 48` then
`python holo.py` for smoke checks. In the fresh directory create `start`
with the Unix timestamp at staging and `run_id` with a unique UUID; run
`python -u ground.py` under a wall-clock timeout. Do not reuse a run ID.

The full archive is filtered for unique, valid targets, with up to four
labels per training screen. Screens in the same ten-minute timestamp block
stay in the same partition. This is not an unseen-application split.
The preflight subset is only for loading checks. WaveUI remains off unless
individual sources have been cleared; UGround is not included. Heads at
depths 4 through 32 use direct spatial attention and offsets. The development
winner is eligible to teach a shallower head only if it beats the generative
baseline. No automatic LoRA, temporal-cache training, or live RL is enabled.

### Local proof and limits

`app_checks.py game youtube` uses a fresh muted Chrome context. Holo chooses
screen points; the harness supplies the requested query, validates controls
and checks that playback advances outside an ad. The seeded 2048 test uses
Holo logits over arrow actions with a no-op mask. `blender_check.py` creates a
private Win32 desktop, shows Holo a real Blender screenshot with a transform
key legend, validates the proposed command, simulates Blender-local events,
and reads the cube transform back. It never directly sets scene properties.
These are **base Holo** checks, not scores for the trained probes or proof
of general planning. Inspect `apps.json` and the per-attempt screenshots.

`rollouts.py` defines a worker protocol, teacher labels on visited states and
a masked group-relative loss. It does not provision Windows Agent Arena or
run a policy on the host. A real isolated worker, verified reset, expert,
policy log-probabilities and task-specific outcome checks are still required.

## Stage 1: Motor A

The existing `nyx-a100` VM hosts ordinary Python subprocesses, not notebook
cells. Closing the monitor has no effect on training. No automatic VM allocation,
keepalive, notebook reset or disconnect is configured by the Motor A scripts. **Colab can continue
billing after the jobs finish.** A runtime loss can destroy unmirrored work.
No software here changes sleep or VPN settings.

| Directory in `results/` and `/content/` | Training | Step limit | Time limit |
| --- | --- | ---: | ---: |
| `nyx_forge_01` | Motion pilot | 40,000 | 60 min |
| `nyx_forge_02` | Theme changes, blocked and stale targets | 36,000 | 90 min |
| `nyx_forge_03` | Tracking among identical objects | 65,000 | 150 min |

The total training ceiling is five hours, not a billing cap. Each job also has
an independent remote `timeout` guard. Transfer requires a successful finish or
plateau, a best checkpoint, and a validation hit rate minus false-action rate
of at least 0.80 then 0.94. A stop, crash, timeout or missing updates prevents
the next launch. After 10k steps, 6k steps without a score improvement over
0.002 stops a run. The identity stage weights its score 75% on look-alikes and
25% on the earlier robustness distribution.

## Monitoring and recovery

- To restart the monitor only, from PowerShell run `& F:\Slipstream\forge\start_monitor.ps1`.
  Requires the installed `colab` CLI, Python, and the local CUDA interpreter
  specified in the launcher. Optional Playwright uses `uv` and local Chrome.
  The server only listens on loopback. No training command runs from the browser.
- The watcher downloads `history.json`, `latest.pt` and `best.pt` through the
  CLI, checks each checkpoint's SHA-256 against the log before replacement,
  and retries partial transfers. A 90-second-old training sample is flagged.
  The watcher stops polling after ten hours or once the queue completes;
  the dashboard remains available. `colab status` can say idle while a
  subprocess is training. Check timestamps and the remote `train.log`.
- Local `evaluations.jsonl` records rolling checkpoint tests, `local.json`
  is the most recent one. `sandbox.json`, `motion_test.json` and `stream.json`
  refer to the best checkpoint they tested. Check step IDs when comparing.
  Diagnostics are in `results/nyx_forge_01/monitor-*.log`, `*.err` and each
  stage's evaluation logs. No credentials belong in these directories.
- To stop the training queue without disconnecting the VM, create `STOP` in
  **the active stage's remote directory**. Example for stage 3:
  `"from pathlib import Path; Path('/content/nyx_forge_03/STOP').touch()" | colab exec -s nyx-a100`.
  This requests a final checkpoint, not a VM release. Use the Colab runtime
  manager separately to end billing only when ready to give up that VM.
- After interruption, verify no trainer is still running. On the same VM,
  from the actual CUDA shell, `python /content/nyx_motor_03.py --out
  /content/nyx_forge_03 --resume` restores the latest training-state snapshot.
  Use matching filenames for stages 1 and 2. The original wall-clock deadline
  is retained, not reset. The optimizer, model, step and CUDA RNG are saved;
  expired and terminal runs cannot be resumed in place. Queue followers that
  exited do not restart themselves. Never relaunch a running job on a CLI timeout.

## What the measurements mean

Motor A is a 369,700-parameter convolutional recurrent specialist trained from
scratch. It receives 128x80 RGB frames and a goal colour, not target locations,
velocities, UIA nodes or an evaluator state. It predicts a contact point two
ticks ahead and whether to act. The last stage shows the intended object first,
then introduces a visually identical distractor. State is reset between clips.
It is not Holo, a general desktop agent, or permission to dispatch mouse input.

Hit rate counts all valid trials, including abstentions as misses. A hit requires
an action within five pixels. False actions use only negative trials. Position
error includes valid trials even when abstaining. The 5070 Ti runs a fixed
2,048-clip challenge with different shapes, clutter, backgrounds and motion.
Repeatedly examining it makes this development data, not a blind benchmark.
The two positional baselines do not provide a safety policy. The identity
challenge uses a separate seed and a nearest-neighbour velocity tracker.

`evaluate.py` measures full eight-frame batch-one GPU inference and decoding.
`stream.py` measures one incremental CUDA Graph step with a device-resident
frame and compares decisions against whole-clip inference. Neither includes
screen capture, dispatch, voice, reasoning or application wait times.

`sandbox.py` uses private offline Chrome fixtures, fixed colour goals and
known slider track geometry. `motion_test.py` renders eight frames in a separate
offline browser, then uses the page's actual pointer event result two simulated
ticks later. Lost and blocked tasks require **no click**. These tests never
send system input. They are not Windows, Dexter, or Skydive benchmark results.
