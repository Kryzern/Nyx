# Gemini 4 visual decision experiments

OpenAI's [announcement](https://openai.com/index/meet-skydive/) distinguishes
seeing new information and clicking from completing tasks in OSWorld 2.1.
The [demo](https://www.youtube.com/watch?v=suIHOhNhgao) also shows puzzle
play and drafting. These experiments are synthetic, not OpenAI's test set or
an official OSWorld run. [OSWorld 2.1](https://github.com/xlang-ai/OSWorld-V2/)
requires matching provider images, gated task assets and hosted sites.

## What changed

`sight.send_prompt` binds pixels and text in a single `send_client_content`
turn. The normal typed Live client uses it with a fresh frame from the stream's
capture worker. The existing background video, pointer protections, preview and
no-screen path remain. Numbered marks, margins, silent guided workflows and
alternative decision schemas are benchmark experiments, not general launcher
defaults. A separate synthetic smoke check used the normal client configuration,
an older background frame and two successive new targets; both proposed clicks
were inside the intended controls. No physical inputs were sent.

## Protocol

Gemini 4 Live receives generated JPEGs and natural-language instructions. No
OCR, local model, coordinates, metadata, candidate labels or correct answers
are supplied to the agent in the raw runs. A private message-only window
receives posted mouse messages; independent hit tests score button-up events.
This measures synthetic image-to-click decisions, not desktop capture, window
focus, animation, or real application acceptance. First-click time starts
before image preparation after connection and includes any intentional delay.
Each single-screen trial uses a fresh connection and scores the first tool batch
only. The workflow benchmark keeps one connection across three screens and
scores the exact sequence. Both use narrower tool schemas than desktop chat.

All paths below are relative to `results/`. Seeds and task families are in the
logs. Model outputs and network performance vary. Held-out families were not
run during tuning; this is not an independently maintained secret test set.

| Log | Protocol | Exact raw | Exact marks |
|---|---|---:|---:|
| pilot | Immediate split | 1/8 | 0/8 |
| lead120 | 120 ms split | - | 0/8 |
| lead250 | 250 ms split | 8/8 | 8/8 |
| delayed | 550 ms split | - | 8/8 |
| ordered | Single turn | 8/8 | 8/8 |
| validation | New layouts, 300 ms split | 6/12 | 0/12 |
| ordered_validation | Same new layouts, single turn | 12/12 | 12/12 |
| blind | Calendar, direction, font weight, ordered parcels | 20/20 | 20/20 |
| dense_dev | 48 controls, ultrawide | 8/8 | 6/8 |
| dense_blind | New dense layouts, raw vs trimmed | 16/16 | crop 16/16 |

The same scenes are paired across methods, not independent extra examples.
The successful raw median/P95 was 1258/2187 ms on `blind` and 1181/2190 ms
on `dense_blind`. Tags competed with small numbers in development, so they
were moved above short controls after `dense_dev`. No marks were used in
`dense_blind`. Timing sensitivity suggests ordering matters; it does not
establish how the service internally schedules messages.

## Chained tasks

Request -> reference -> reviewer: image tool responses stalled twice
(`flow_parts`); separate blocking turns got 3/3, median 10.704 s (`flow_turn`).
Silent acknowledgements got 3/4 (`flow_silent`). Restating the original request
with each new screen and asking for no narration got 5/5, median 2.409 s
(`flow_guided`). These are small runs with different sample counts.

`flow_blind`: a new project -> owner's draft -> original ticket workflow,
10/10 exact, 30 correct button-ups. Median 4.096 s to the third receipt.
No retry was used. Screens reshuffle rows at each transition. The harness
provides the next image and step number; the model must remember both fields.

## Decision limits

`merge-silent` and `merge-compare` used the same 16 balanced immediate-score
boards. Gemini 4 Live chose 16 legal moves but only 8/16 best axes directly,
7/16 with requested axis scores. Random axis choice averages 50%. `merge-trace`
timed out on the second trial; `merge-trace-fresh` achieved 8/16. `merge-hydrogen`
returned 503; a separate six-board `merge-h6` batch got 6/6 but took 155.56 s.
Not a head-to-head comparison. `merge-reader300` read 160/160 cells correctly
on ten other boards; its greedy move selection is deterministic code and
excluded from cloud decision accuracy. No trained local model was used.

The benchmark is not a game win, a sustained reaction-speed claim, or evidence
of universal desktop accuracy. Small targets, long sessions, real app redraws,
unseen applications and interruption handling still require separate tests.

## Typed feedback timing

`bench/speedbench.py` runs the production Gemini 4 Live chat configuration, video
worker and tool receiver with a synthetic replacement for the desktop. Unlike
`bench/flowbench.py`, it does not narrow the model's tool schema. It requires only
normalized clicks and stops at the first wrong action or after 15 seconds.
The hidden fixture reorders three pages and checks project, owner and ticket.
It records model commands, not Windows input latency.

`results/speed_holdout.jsonl` had 4/5 fast completions vs 0/5 standard. One
fast run identified the right ticket without selecting it. After clarifying
the follow-up, `results/speed_timed.jsonl` used five new paired seeds
654217-654221 with alternating order. Fast completed 5/5 (median 3693 ms to
third action), with no extra action in the next three seconds. Standard
completed 0/5 (three stopped after one action, two missed the next target).
Median first command: 898 ms fast vs 973 ms standard. Median first command
to fresh image submitted: 85 ms fast vs 377 ms standard. This latter metric
does not include server processing, and the synthetic JPEGs are pre-rendered.
There is no valid full-workflow speedup ratio because standard had no
completions. These are new layouts of a known workflow, not new applications.

## Native application checks

`bench/appbench.py` uses real Windows client-area captures, not generated images.
The time starts before capturing the region and ends at matching state readback.
Connection setup, test resets and speech are excluded. Each trial is a new
Gemini 4 Live session; the agent sees only the cropped grid and task. The
controller does not substitute the requested digit or letter for a prediction.

- `calc_raw` -> `calc_native`: 0/4 to 4/4 same three-digit goals after adding
  UI Automation Invoke on supported CoreWindow buttons. Median 632.5 ms.
- `calc_burst`: 4/5 ordinary vs 5/5 compact on six-digit development goals.
- `calc_unseen`: 6/6 in each arm on the same six new sequences, alternating
  order. Median 755.5 ms vs 671.5 ms. The compact prompt was shorter as well
  as using integer pairs, so this does not isolate the effect of encoding.
- `map_raw`: 5/5. `map_unseen`: 4/6; W landed on V and B on A.
  `map_zoom` retried the same goals enlarged 3x. Five correct (including both
  misses); the window/stop guard interrupted trial six before dispatch. This
  is a partial replay, not independent validation of zoom.

The final production chat config exposes both tools. Its schema and routing
were checked offline, not timed in the real-app runs with both tools exposed.

## Real reactive input

`bench/reaction.py` measures from completion of the random stimulus's input dispatch
through verified display readback. The next number is not in the prompt.
Each decision selects two buttons; the benchmark performs setup and scoring.
No home desktop imagery is used. The display crop is resized above the keypad.
The named and coordinate arms use different restricted prompts.

`react_dev` had 3/6 correct coordinate sequences. `react_named` had 5/5 per
arm on five new numbers. Fixed versus adaptive median frame readiness was
97.0 vs 52.8 ms; verified completion 1315 vs 942 ms. Cloud variability is
much larger than the capture delta. The adaptive condition waits for changed
then stable display pixels, with a 150 ms polling budget.

Persistent default vs low media resolution on identical sequences:

- `react_chain` / `react_low`: 10/10 each, 1712 vs 1256.5 ms median.
- `react_default_test` / `react_low_test`: 8/8 each, 1367 vs 1049 ms median.
  Low ran first on this second seed. Total wall times including test resets
  were 12.729 vs 11.465 seconds, excluding connection. These are small sets
  of one task, not a general latency claim or proof of provider-side resizing.

After these runs, the controller gained whole-batch button preflight and
reuse of repeated label positions within a batch. A separate Windows smoke
test verified 828 using that path. The timed trials predate that adjustment.

## Adaptive stream (experimental)

Direct BGRA JPEG encoding replaced the intermediate BGR conversion. For the
local 3440x1440 DXGI capture benchmark, native median went from 18.951 to
14.918 ms, with identical JPEG bytes in a same-frame comparison.
`results/stream_local.json` contains only byte counts: across 20 samples of
a low-motion desktop, full JPEGs totalled 6,190,594 bytes, versus 772,035
for adaptive background only (10 skipped). This excludes ordered images,
protocol overhead and token accounting; it is not a quota or billing metric.

`bench/speedbench.py --stream` compares two fast chat paths, with the same synthetic
1200x750 app placed on a 3440x1440 canvas, not real app capture. `stream_pair`
used the initial conservative 3% change threshold; both arms completed 4/4.
After tuning to 0.6%, `stream_fresh` (seeds 715628-32) had median recorded
feedback times of 93 ms standard and 38.5 ms adaptive. Standard passed 5/5,
adaptive 3/5: one wrong selection and one extra action. A verification prompt
revision (`stream_verify`) passed both replays and 4/5 new seeds 518332-36.
One third selection was wrong. Successful new runs had median 5119 ms to the
last action. No demonstrated end-to-end speedup; adaptive streaming is opt-in.

## Known-path navigation

`bench/pathbench.py` uses one synthetic Win32 app with six real BUTTON controls.
It shuffles labels on each page and records WM_COMMAND receipt time. All three
labels are specified in advance; this does not test discovering a route.
The timer starts after connection and stops at the third receipt, excluding
confirmation narration. The harness requests each protocol explicitly and
uses the production tool config, not the whole desktop video loop.

`via_dev` exposed one protocol mismatch (clicktext instead of button); this
pilot is separate from `via_holdout` seeds 893215-20. After clarifying the
requested protocol, one-call via and per-screen button both completed 6/6.
Median times were 1110.5 vs 3972 ms. All six pairs favored via. First-to-last
receipt medians were 105.5 vs 2672 ms. No inference was needed for the two
intermediate transitions with via. `via_direct` supplied labels without Gemini
on 12 layouts (including the same six), 12/12 at 158.5 ms median. These are
not measured third-party app or Skydive results.

## Windows pen receipt

On a new untitled Paint canvas, a 120x30 diagonal made with posted mouse
messages and held-button flags produced zero pixels below 200 in any RGB
channel on white. The same path with synthetic pen contact produced 386.
In `paint_face.json` Gemini 4 Live received the test client image on a
black primary-screen-sized background, with Paint already focused. The
test restricted dispatch to paths wholly within the known white rectangle.
Gemini produced two eye strokes and a smile curve. All three changed the
requested pixels. A separate circle completed the outline. `paint_fast.png`
is a second, scripted four-path execution after timing adjustments, 1163 ms
including ink checks but excluding model time. `paint_receipt.png` shows
both results and the diagonal. Neither is a benchmark of autonomous app
selection or a generic guarantee that the rendered subject is correct.
