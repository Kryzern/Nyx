# Phase 5: local InnerZoom

Run from the repository root with the Forge CUDA interpreter. All stages use
the hash-checked Phase 4B step-234 checkpoint merged in memory. No VM, training,
desktop-wide input or changes to the default grounding policy are involved.

```powershell
$py = 'F:\dexter\src\server\.venv\Scripts\python.exe'
& $py -B -u forge/phase5_recall.py
& $py -B -u forge/phase5_zoom.py
$env:TORCHINDUCTOR_COMPILE_THREADS = '1'
foreach ($mode in 'bf16','fp8','int8','compile','prefix') {
    & $py -B -u forge/phase5_speed.py $mode
}
uv run --no-project --python $py --with playwright python -B -u forge/phase5_apps.py youtube blender chrome
```

Use one writer at a time. The recall command starts a new run. Each later
command follows `results/nyx_phase5/current.json`. The read-only Forge API
exposes `GET /api/phase5` and embeds `phase5` in `/api/status` and `/api/ground`.
`ready` means a stage finished, `complete` means the app suite finished;
check each outcome separately. `coarse`, `results`, `policy`, `zoom_latency`,
`speed`, `apps`, and `attempts` contain measurements, not live action controls.
Per-example traces, SHA-256 digests and app screenshots stay local.

## Evaluation

Recall uses the fused L20/L24 and spatial cell probabilities. `raw3` counts
the three highest-ranked cells, `top3` excludes windows overlapping a previous
one by more than half their area. Both center inclusion and full containment
are reported. This is coverage, not grounding accuracy. Inference uses only
one native 1344x768 window, not an oracle choice from three. Crops shift at
edges, pad undersized axes and never resize source pixels.

Only OS-Atlas **dev** chooses thresholds. At the selected setting, run a
second pass if either source dimension exceeds the global view or the peak
probability is below 0.10. Accept the mapped point only if in frame and the
crop confidence is at least half the first confidence. Keep the first point
otherwise. `always_accept_hits` is diagnostic, not an alternative chosen on
test data. The reports compare matched predictions using half-open boxes.
ScreenSpot-Pro is the pinned English set documented in `PHASE4.md`.

## Speed and controls

Timing uses synchronized single-image calls, three warmups, 32 measured
OS-Atlas examples, including resize but excluding capture and dispatch. FP8
and INT8 use actual quantized GEMMs for the 24 decoder MLPs; `compile` uses
Inductor for the same MLPs. These are not whole-model quantization results.
`cuda_graph` captures the BF16 decoder and readout, not the ViT. Fixed input
layout right-pads after the real prompt and uses dynamic readout indices.

`cached_view` reuses exact visual embeddings across queries. `changed_patch`
reuses independent patch projections only: a changed pixel invalidates global
attention. `graph_zoom_repeat` repeats identical screenshots and queries.
`prefix_warm` deliberately changes prompts, including mismatched targets;
`prefix_labelled_train` uses 33 additional real labels on 11 unchanged
training screens for timing only. Both start from prepared views. The prefix
experiment saves full-attention K/V and DeltaNet convolution and recurrent
states. It is not numerically identical to a full pass. No experimental
precision, graph or cache path is used to authorize an app action.

The app checks use the original BF16 inference path with the locked zoom
rule. Chrome runs in isolated headless contexts, with a fixed search query
and permitted-control checks on muted YouTube. Blender starts a factory
scene on a private Windows desktop with the cube deselected. The model must
place the click; a scene ray check may veto it but cannot retarget it.
Selection is verified before requesting a constrained keyboard proposal
from the same merged model. The final rotation is read from the scene.
These are bounded harness outcomes, not general desktop-agent scores.
