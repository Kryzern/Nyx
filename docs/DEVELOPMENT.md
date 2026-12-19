# Development notes

Nyx was called Slipstream while it was being built, so the code and these notes still use that name in places.

## V2 quick start

Open the target app, then run `StartV2.cmd`. Select the display and enter
part of the window title. Check the matched title before choosing P (preview)
or E (execute). Gemini 4 Live receives the **whole selected display** in both
modes. Keep private windows off that display. This launcher runs one typed
goal with ordered high-resolution frames. `Start.cmd` still launches V1.

F12 interrupts V2 even if another monitor has focus. Physical input on the
agent display also interrupts. Already committed input is not undone.
For deliberate repeated clicks, request one batch of at most four actions.
The agent rejects identical consecutive batches and can stop as `stalled`.

The optional expected output is an exact, case-sensitive UI Automation
Text label (also `--expect-text` in `nyx/v2_agent.py` and `v2_stream.py`).
For example, if an app exposes `Display is 42`, enter that whole label.
`done` verifies that label, not how it got there. A pre-existing label
can match; it cannot prove a file was saved or a drawing is correct.
Without independent text evidence, the outcome is `unverified`. Inspect
the result before trying again. The continuous video driver remains
experimental; its performance has not been established by offline tests.

Windows x64 prototype. Run `Start.cmd` and choose P first. Live checks GEMINI_API_KEY,
then GOOGLE_API_KEY, then Windows Credential Manager (Windows Credentials >
Generic Credentials > Slipstream/Gemini), then prompts privately.
Try "Open Calculator". Preview prints proposals but never injects input. Restart
and choose E to execute. Hold F12 to terminate, including during model calls.
Type a message and press Enter. `/quit` exits. The launcher uses `live --chat`
with no microphone or speaker playback. Omit `--chat` for voice mode.
With screen sharing enabled each typed request includes a new full-resolution
JPEG and the instruction in one ordered Live turn, in addition to background
video. This consumes additional image tokens. `--no-screen` remains text-only.
In typed Gemini 4 Live execution, eligible clicks and scrolls now get a silent
tool acknowledgement followed by an ordered fresh image after the turn ends
and at least 80 ms have elapsed. Up to six such follow-ups per typed request
can add image tokens. For the old background-video-only feedback path use
`nyx/slip.py live --chat --execute --standard-feedback`. Preview, voice, hover,
other models and no-screen operation do not use the fast path.

## Model policy and audit

The only allowed cloud model by default is `gemini-4-live`. `--model` cannot
override this rule. Only the separate `bench/mergebench.py --hydrogen` experiment
can request `gemini-4-hydrogen`, and only if `SLIPSTREAM_ALLOW_HYDROGEN=1`
is also set. No fallback. Local mode still allows arbitrary loopback models.

`results/model-audit.jsonl` records UTC timestamps, model, provider, purpose,
session ID and event for blocked requests, connections, Live sends, generation
attempts and loopback requests. No message bodies, desktop images, audio,
tool arguments, keys or responses go into this log. A send event is an SDK
attempt, not a billing receipt. Audio produces one entry per chunk. Log writes
must succeed before sending. This covers Slipstream, not other clients using
the same Google project. Existing console and benchmark output are separate.

```powershell
Get-Content .\results\model-audit.jsonl -Tail 10 | ConvertFrom-Json | Format-Table utc,provider,model,purpose,event
```

## Continuous pen input

Use a blank drawing surface with a contrasting freehand brush selected.
In execution mode try "Focus Paint and draw a round smiley face with two
oval eyes and a curved smile in the center of the blank canvas."
The controller uses Windows synthetic pen contact, not pasted shapes,
app-specific drawing commands or posted clicks. Apps must support pen
input. F12, a changed foreground window or a superseding typed instruction
interrupts the stroke. Already drawn pixels are not rolled back.

`stroke X Y X Y ...` draws a connected polyline, `curve` takes three or four
Bezier points, `circle X Y R` uses a radius in thousandths of the shorter
display dimension, and `ellipse X Y RX RY` uses axis-relative radii.
Coordinates are normalized across the primary display (0-1000 per axis).
For each path Slipstream checks for changed pixels within four pixels of
at least 75% of the centerline. Insufficient change pauses the batch. This
can reject retracing, low contrast tools and delayed rendering. It does not
recognize the intended subject. `drag X1 Y1 X2 Y2` is a separate single
pen gesture; it requires visual confirmation of the destination instead.

## Blender

`open blender` focuses an existing Blender instance or launches a standard
Program Files installation. Use one Blender window, English Layout workspace,
Object Mode, viewport overlays on, and the default F3 operator search. For a
direct test in typed chat with Blender already open, enter `/addmesh Torus`.
It focuses Blender and runs locally; Live background video remains enabled.
This adds at the 3D cursor and does not remove anything. Preview never sends keys.

The `addmesh Torus` tool moves the virtual pointer over the viewport, checks
the search popup, types real letter keys, and checks the first mesh result
and active object label using Windows OCR. A missing verification pauses
automation; inspect the scene before retrying because Enter may already have
run. Object names are visual evidence, not a geometry or topology check.
The standard-layout test on Blender 5.2.2 verified a torus and a cone in a
separate factory-startup instance. The full cube deletion sequence was not run.

## Known navigation paths

For read-only navigation across 2-4 successive pages in one window, give the
exact ordered button names. Gemini can propose a single route instead of
waiting for another image after every step. Alternatively, in typed mode:

```text
/via Projects > Reports > Summary
```

This example requires buttons with those actual accessible names. `/via`
bypasses model planning but not the Live connection or background video.
Use only when the labels are known in advance. A route requires the next
button to be absent before each click, then the previous button to disappear
and the new one to appear within a 1.2 s polling budget. Persistent navigation
bars, links and menus that open separate windows are not supported. An error
can mean earlier steps ran; check the dispatch count and actual window.
The last press is not itself proof the destination loaded. The controller
checks button identity, not the business effect of a label.

`bench/pathbench.py smoke --check` opens a private native test window and exercises
successful, missing, duplicate and stale controls without Gemini.
`bench/pathbench.py demo --direct --count 6` tests explicit routes locally.
`bench/pathbench.py paired --seed 893215 --count 6` compares Gemini 4 Live decisions
on the same screens, alternating protocol order. Use new log names each time.

Execution uses an animated, click-through virtual pointer. Movement, clicks
and scrolling use window messages, except single clicks on supported Windows
CoreWindow buttons use UI Automation Invoke. Neither repositions the Windows
pointer. Move the virtual pointer over a pane before scrolling.
Some apps require physical input and may ignore messages. There is no automatic
physical mouse fallback. Keyboard input and foreground focus are still shared.
The silent cursor glides for up to 440 ms with a tapered cyan streak. Clicks
dispatch independently of the animation; continuous bursts can skip visual stops.
Use `open display` or `open advanced-display` for Windows Display Settings.
`monitor` and `hdr` query active displays' Windows model names and hardware IDs
without opening a window. HDR flags require Advanced Color Info 2 support.
`key win+i` launches Settings directly. Ctrl+C exits Live chat.

Live sends typed messages (microphone audio in voice mode), primary screen JPEGs
(about 1 Hz), and action results including the foreground title, requested display
details and inspected window text to Google. Preview sends these too.
Use `live --chat --no-screen` to omit images, not titles. Check your project's quota
and billing; no free usage guarantee. Actions and transcripts print locally.
Test on a clean desktop without sensitive data. Execution is real, not sandboxed:
instructions to avoid dangerous actions are not enforcement. F12 cannot undo input.
The active window can change between observing and dispatching. Stop and restart
if the session disconnects or the monitor configuration changes.

From PowerShell in F:\Slipstream:

```powershell
.\.venv\Scripts\python.exe nyx/slip.py live --no-screen
.\.venv\Scripts\python.exe nyx/slip.py bench
.\.venv\Scripts\python.exe -m unittest
.\.venv\Scripts\python.exe nyx/slip.py local --model YOUR_MODEL --port 8080 --task "Open calculator"
.\.venv\Scripts\python.exe nyx/slip.py stdio
```

Append `--execute` for real input. Local mode uses a separately running
OpenAI-compatible `/v1/chat/completions` server on 127.0.0.1. It needs a model
that produces JSON and understands images (or use `--text-only` for title-only
context). Preview runs one step. Execution runs up to 12 model calls.

For other apps spawn `stdio` once and send one JSON object per line. Read one
JSON line from stdout per request. Diagnostics go to stderr. No listening port.

```jsonl
{"help":true}
{"observe":true}
{"actions":["open notepad"]}
{"actions":["type Hello from Slipstream"]}
```

Observe returns a native-resolution base64 JPEG and active title. For exact pixel
inputs use `clickpx X Y` or `movepx X Y` relative to the primary display's top left.
`click X Y` remains normalized to 0..1000 per axis. `clicktext Settings` and
`clicktext-left Tempest` use local Windows OCR in the active window or its left
third and require a single exact match. Preview reports resolved pixels without
moving the mouse. Wait for the right window before
typing. `dispatched` counts commands sent, not verified outcomes. `ms` measures
controller time, not UI completion. Live's mic-to-tool estimate starts at the
last audio chunk above a fixed amplitude threshold; background noise can skew it.

Use `focus discord`, then `server Hugging Face` in a separate call. Slipstream
hovers over visible icons and requires two matching tooltip reads before clicking.
Use `channel general` for a visible channel. Navigation checks the Discord title
and skips already-selected destinations. Raw clicks in the server and channel
lists are blocked; if OCR cannot uniquely locate a row, it does not click.
Preview does not hover.
Follow-up terminal messages
restore the last explicitly focused app. Messaging instructions ask the model
to confirm the recipient and exact text; this is not a technical send barrier.

Reinstall with `uv venv --python 3.12` and `uv pip install -r requirements.txt`.

## Visual targeting benchmark

Run `.\.venv\Scripts\python.exe bench/clickbench.py --count 120 --seed 1357` on an
interactive desktop. It opens a temporary foreground window, then restores the
previous window. F12 or loss of focus stops it. Each round repaints 5-17 pixel
squares with four similar-colored neighbors and 50 distractors. All methods get
the same approximate center (up to 12 pixels of error per axis before conversion
to normalized coordinates). `snap X Y` uses local contours. `snap X Y #RRGGBB`
uses a supplied fill color; `approx` perturbs each color channel by up to 14.
Ambiguous targets are rejected. The benchmark counts actual button-up messages
and measures command-to-receipt latency and successful hits per second including
redraw. It tests the local controller, not Gemini's ability to locate targets,
network latency, game strategy, or app-specific input support.

## Window benchmark

`clickwin X Y` uses the active window's edges as 0 and 1000. `inspect` returns
numbered OCR rows. `pick ID` rechecks the window and the original text pixels
before clicking. Reinspect after any layout change.

```powershell
.\.venv\Scripts\python.exe bench/uibench.py --count 100 --seed 87136
.\.venv\Scripts\python.exe bench/uibench.py --live --count 8 --seed 90217
```

Keep the benchmark window in front. Scenes randomize theme, size, placement,
text scale, order and the status shown after a correct click. The local run
supplies an exact label to `clicktext` and reads the next screen via `inspect`.
The live run uses Gemini API quota and a new session per task. Only generated
frames and allowlisted synthetic labels are transmitted. The runner restricts
actions to the test surface and prevents further clicks after navigation. It
scores a real in-bounds button-up and whether the spoken transcript contains
the expected status word. Latency to click excludes connection setup.

## Merge decisions

`bench/mergebench.py` scores an original 4x4 numeric slide-and-merge fixture, not a
desktop game. The default makes Gemini Live calls with generated JPEGs, trial
numbers and a fixed instruction. It never reads the desktop or posts keystrokes.
Use `--fresh` to isolate each turn; without it a persistent session may stall.
`--reader` asks Gemini for 16 cells and scores moves locally. `--reflex` needs
no API calls or model: it compares thresholded glyphs to the known font at fixed
grid positions. Its speed is not a claim about unfamiliar UIs or Windows input.

```powershell
.\.venv\Scripts\python.exe bench/mergebench.py --fresh --count 10
.\.venv\Scripts\python.exe bench/mergebench.py --fresh --reader --count 10
.\.venv\Scripts\python.exe bench/mergebench.py --reflex --count 1000 --seed 1037
.\.venv\Scripts\python.exe bench/mergebench.py --reflex --play --count 500
```

Balanced trials reject equal-scoring axes. Opposite arrows tie, so random chance
is 50%. Reproduce with the same count and seed. `--play` chains decisions with
seeded spawns. Optimal means highest immediate points, not long-term strategy.
Live latency measures frame send to tool call, excluding setup and turn teardown.

## Gemini 4 visual arena

See [the evaluation report](EVALUATION.md) for methods, caveats and artifacts.
The following runs use Gemini quota. Use a new output name for each run; the
arena and workflow runners refuse to overwrite existing logs.

```powershell
.\.venv\Scripts\python.exe bench/arena.py my_split --lead 0 --rounds 2
.\.venv\Scripts\python.exe bench/arena.py my_ordered --rounds 2
.\.venv\Scripts\python.exe bench/arena.py my_holdout --held --rounds 5 --seed 936713
.\.venv\Scripts\python.exe bench/arena.py my_dense --dense --mode paired --rounds 4 --seed 818040
.\.venv\Scripts\python.exe bench/flowbench.py my_transfer --transfer --seed 314098 --count 10
.\.venv\Scripts\python.exe bench/mergebench.py --silent --count 16 --seed 9441
```

`--lead` tests separate realtime image and text messages instead of one ordered
turn. `--silent` acknowledges merge actions without requesting a spoken reply.
`--compare` and `--trace` change the cloud tool schema, not the local scorer.
`--hydrogen` is a separate slow reasoning batch, not Live or interactive play.

To compare the two feedback paths with real Gemini 4 Live and synthetic screens:

```powershell
.\.venv\Scripts\python.exe bench/speedbench.py my_timing --count 3 --seed 654217
```

Each seed uses two Live sessions in alternating order. The actual video loop,
typed prompt delivery, model instructions and tool receiver run against a
synthetic three-page fixture. No desktop capture, physical input or other
model is used. The timer excludes connection setup. `feedback_ms` ends at
frame delivery to the SDK, not confirmed model processing. The fixture waits
three seconds for unwanted extra actions after a successful third selection.

## Real Windows app benchmark

`bench/appbench.py` opens and closes a new Calculator or Character Map window and
uses real input. Keep the display unlocked and the window in front. Only the
keypad or character grid JPEG goes to Gemini 4 Live. The test restricts clicks
to digits or grid cells, then checks the actual display or selected character.
It does not press Equals or Copy. Use a new log name per run. `--probe` saves
the crop locally without calling Gemini. `--scale 3` enlarges the test crop.

```powershell
.\.venv\Scripts\python.exe bench/appbench.py calc my_digits --paired --digits 6 --count 6 --seed 389762
.\.venv\Scripts\python.exe bench/appbench.py map my_grid --scale 3 --count 6 --seed 571062
```

In fast typed chat, Gemini can use `tap` for 1-8 normalized click pairs on
stable layouts. It runs through ordinary desktop validation and focus checks.
Never request a burst across a page change. The app benchmark uses a narrower
tool prompt and manually chosen window regions; regular chat uses the whole screen.

## Reactive decisions

`button <name>` uses Windows UI Automation to locate a unique visible enabled
button, then checks its name and process at the point before invoking it. A
single digit also matches its English word. Only group stable button commands
together. A changed or unavailable control stops the batch without mouse fallback.

`bench/reaction.py` starts a new Windows Calculator, enters unpredictable two-digit
numbers and asks Gemini 4 Live to append their reverse. It sends only the display
and keypad crops, never the target number as text. Keep Calculator in front.
`--named` permits only two digit button commands. Without `--persistent`, both
fixed and adaptive waits are tried per value. Persistent mode uses one Live
session and adaptive timing. Use fresh output names. Runs consume API quota.

```powershell
.\.venv\Scripts\python.exe bench\reaction.py timing_run --named --count 5 --seed 83416
.\.venv\Scripts\python.exe bench\reaction.py chain_run --named --persistent --low --count 8 --seed 73069
.\.venv\Scripts\python.exe nyx/slip.py live --chat --execute --low-resolution
```

The optional Live media resolution setting is experimental for dense screens.
The normal launcher preserves detail. Adaptive settling is confined to the
benchmark's isolated display crop unless the experimental stream below is enabled.

## Adaptive stream (experimental)

`.\.venv\Scripts\python.exe nyx/slip.py live --chat --execute --adaptive-stream`
enables reduced background frames in fast Gemini 4 Live chat. At each background
tick it samples motion. Identical samples get a five-second heartbeat; tiny
changes may wait up to two seconds. Background JPEGs are at most 1720 pixels
wide. Typed requests, explicit refreshes and eligible follow-ups still get a
fresh native JPEG. After a large stable change a follow-up can leave before the
normal 80 ms delay. This is not proof that the app has completed the action.
Keep the standard launcher for reliability: the experiment missed a selection
on an unseen workflow. `--low-resolution` is a separate model-side setting.
Run `.\.venv\Scripts\python.exe bench/speedbench.py my_stream --stream --count 3`
to compare both variants on paired synthetic ultrawide screens using API quota.
