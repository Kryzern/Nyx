# Phase 6: multi-view selector

This is an opt-in local experiment. The Phase 4B model, Phase 5 policy,
desktop defaults and frontend are unchanged. The new learned component is
an 18-weight linear ranking model, not a new backbone or an RL policy.

## Reproduce

Use the Forge Python environment from the repository root. Only the first
command fetches public training data. Skip that command if the training
manifest exists. Keep one writer per run and run stages in order.

```powershell
$py = 'F:\dexter\src\server\.venv\Scripts\python.exe'
& $py -B -u forge/phase6_data.py
& $py -B -u forge/phase6.py --new
& $py -B -u forge/phase6.py --stage fit
& $py -B -u forge/phase6.py --stage evaluate
& $py -B -u forge/phase6_verify.py
uv run --no-project --python $py --with playwright python -B -u forge/phase5_apps.py --phase6 blender chrome
```

`--new` starts a separate run. Omit it to resume collection from the latest
64-example boundary. `results/nyx_phase6/current.json` points to the run.
The local monitor serves `/api/phase6` and embeds the same state in
`/api/status` and `/api/ground`. `status` tracks execution; `apps` records
individual outcomes. `traces` contains SHA-256 digests for the proposals,
selector, decisions and timings. No screenshots are served by this API.

## Method

Start with the verified merged Phase 4B model. On smaller frames with global
peak probability at least 0.20, use that proposal directly. Otherwise run
one additional batch containing the native window, a 672x384 window enlarged
to 1344x768, and (on uncertain large screens with a separated second peak)
another native window. Map proposals back to the screen, discarding padding.
The selector sees confidence, margin, local probability mass, view type,
scale, edge proximity, distance and inter-view agreement. It never receives
the benchmark identity, instruction, target box or correct-view label.

Train with supervised logistic loss on correct-versus-incorrect pairs.
Normalize the pairs within each instruction. Of 1,536 training instructions,
484 discriminated between views (1,082 pairs). The training data combines
192 existing OS-Atlas training screenshots with 192 new screens across 25
GroundCUA applications. Each has four labels. The GroundCUA revision and
upstream MIT license check are shared with Phase 4B. Exclusion uses Atlas
time groups and image digests, with file hashes for ScreenSpot-Pro. It
does not establish absence of near duplicates or pretraining overlap.

OS-Atlas dev selects the regularization strength from four values. The
saved selector is hash-checked before evaluation. `any_hit` is an oracle
count, not a deployable score. The comparisons use the same held-out
instructions and half-open target boxes as Phase 5. These benchmark sets
have been used across research rounds; they are not a fresh blind test.
Exact paired p-values treat examples as independent, not clustered by app.

## Run 9cb8a0abb7774026a63132e060a9d1c8

| Split | Phase 5 | Detail choice | Phase 6 | Full Holo |
| --- | ---: | ---: | ---: | ---: |
| OS-Atlas dev | 261/384 | 277/384 | 278/384 | 241/384 |
| OS-Atlas test | 267/384 | 279/384 | 284/384 | 241/384 |
| ScreenSpot v2 Windows | 150/159 | 155/159 | 155/159 | 154/159 |
| ScreenSpot-Pro English | 736/1581 | 891/1581 | 927/1581 | not measured |

Detail choice is a diagnostic replay of the batched candidates, using the
global proposal when the detail view is skipped or invalid. It is not an
independent accuracy run of the single-crop implementation. Batch shape
can affect BF16 near-ties: the Phase 6 global-only test count is 234/384
versus the Phase 5 batched 233/384. Do not attribute all differences to
the selector alone.

Matched latency uses three warmups then 32 OS-Atlas test images in rotating
order, synchronized on the RTX 5070 Ti. Phase 5, standalone detail and Phase 6
medians were 546, 572 and 799 ms, respectively. Phase 6 p95 was 1083 ms.
This includes resize and proposal generation, not capture, app verification,
input dispatch or time to visible response. The accuracy improvement comes
at a substantial latency cost.
