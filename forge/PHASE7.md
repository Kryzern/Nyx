# Phase 7: cost-aware grounding and isolated recovery

Local experiment only. No cloud job or change to the default desktop controller.
Run `4c6fd1d3a60f46889bae290513d016eb` used the verified Phase 6 selector
and the in-memory merged Phase 4B checkpoint. Forge serves `/api/phase7`
and embeds the same object in `/api/status` and `/api/ground`. `complete`
refers to execution, not a deployment approval. `apps` is the most recent
outcome for each task; `attempts` includes failures.

## Reproduction

From the repository root, use one writer and the existing Phase 6 artifacts,
local benchmark files and model cache. Allow about 2 GB per feature cache.

```powershell
$py = 'F:\dexter\src\server\.venv\Scripts\python.exe'
$env:HF_HUB_OFFLINE = '1'
& $py -B -u forge/phase7.py --new
& $py -B -u forge/phase7_student.py
& $py -B -u forge/phase7_policy.py
& $py -B -u forge/phase7_eval.py
uv run --offline --no-project --python $py --with playwright python -B -u forge/phase7_apps.py
```

Omit `--new` to resume collection. The cache contains single-frame Layer 24
attention maps and global probabilities/offsets for training and dev only.
Shards and checkpoints are written via temporary files and SHA-256 checked
before loading. The model does not receive IDs, boxes or split names.

## Selection

- Train the residual spatial student on 1,536 labeled views; imitate only
  verified non-global teacher hits. Use region supervision and KL to the
  original global distribution, with stronger imitation for 290 corrections.
  Epoch 9 scored 235/384 dev versus 222 for the original global pointer.
- Estimate the gain of detail and full MultiZoom over global using ridge
  regression on training outcomes. The cost knob penalizes extra views,
  not wall-clock milliseconds. Fit a separate pairwise verifier with local
  luminance and edge evidence. Its override was effectively disabled by
  selection, and no held-out case took the full branch.
- On OS-Atlas dev, pick the lowest crop count within two hits of the
  better of the best sweep entry and Phase 6. The locked policy scored
  283/384 on dev and requested 245 extra crops. Dev sweep uses the previous
  batched candidate traces; evaluation reruns actual routed inference.
  Historical benchmarks have been used in earlier rounds, not a blind test.

| Held-out set | Single-pass student | Routed Phase 7 | Phase 6 |
| --- | ---: | ---: | ---: |
| OS-Atlas Windows | 240/384 | 281/384 | 284/384 |
| ScreenSpot v2 Windows | 149/159 | 152/159 | 155/159 |
| ScreenSpot-Pro English | 305/1581 | 891/1581 | 927/1581 |
| Median ms | 305 | 596 | 853 |
| p95 ms | 348 | 703 | 1123 |

Accuracy uses half-open boxes. Matched latency rotates method order over
32 OS-Atlas test examples after three warmups, with CUDA synchronization.
It includes preprocessing and prediction, not screen capture or dispatch.
Phase 7 lost 45 prior Pro hits and gained nine. Do not promote this run as
an accuracy improvement. Large professional screens were not well represented
by the OS-Atlas dev routing objective.

## Recovery

Separate tabular Q-learning with four observable states, three actions
(retry, wait, stop) and at most three follow-ups. This does not update the
4B weights. The offline Chrome fixture simulates transient and permanent
dialogs, dropped input, moved, missing, ambiguous and steady controls.
The policy never receives the scenario name. The browser harness vetoes
stale, ambiguous, blocked and wrong-target clicks. A correct completed action
or correct refusal earns +1; an incomplete task earns -1, a wrong click -5,
and waits and retries cost 0.08 and 0.18 respectively.

After 84 training episodes, the frozen table passed 42/42 on different
seeds versus 24/42 for a single attempt without recovery. This is not
a comparison to the prior guarded recovery system or arbitrary desktop apps.
The standard Chrome suite passed 54/54. The first two private Blender runs
selected the cube but rejected malformed or invalid commands. The final run
passed after adding grammar-constrained retry. The grammar allows G/R/S,
all three axes, 0-999 and Enter/Esc. Only the isolated fixture's exact
rotation syntax can execute. The scene independently confirmed 45 degrees.
