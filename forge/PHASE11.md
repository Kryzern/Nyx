# Phase 11: practising the second choice (2026-12-22)

`own3` is the best pointer so far: 219 of 324 on the Pro slice (67.6%), against 215 for phase 9's `click1`.
The lead is small: 18 targets gained, 14 lost.

## Why this phase
Of 134 icon targets on the Pro slice, `click1` has the right area among its three close-ups 114 times, picks it 85
times and clicks it 59 times. 61 of its 75 icon misses are more than 120 pixels from the target, so it mostly takes the
wrong icon. Phases 9 and 10 trained against easier wrong answers than it meets when it clicks.

## What changed
- `late_pointer.py`: the second look has its own copy of the shared modules. The first look cannot change.
- `phase11_train.py`: each question sees the pointer's own three proposals.
- `phase11_data.py`: 6,361 requests on professional software from Click-100k. About 47 of 48 sampled labels were right.
  Six whole programs (200 targets) never train and serve as a check.
- `phase11_gta.py`: 838 Office, browser and settings screens, 473 icon names. About 36 of 40 sampled names were useful.

## Results
Practice is 247 older checks plus the 200 targets on unseen programs. Pro is the same 324 development targets as before.

| Model | Older /247 | Unseen programs /200 | Practice /447 | Pro /324 | Pro icons /134 | Pro text /190 |
|---|---|---|---|---|---|---|
| `click1` (phase 9) | 155 | 155 | 310 | **215** | 59 | 156 |
| `own1`, 750 of 1,500 screens | 145 | 168 | 313 | 213 | 60 | 153 |
| `own1` and `click1` averaged | 154 | 165 | 319 | 214 | 62 | 152 |
| `own2`, 800 screens from the average | 156 | 165 | 321 | 214 | 66 | 148 |
| `own3`, 400 more with 44% icon targets | 158 | 170 | **328** | **219** | 64 | 155 |

- `own2` against `click1` on Pro: 13 gained, 14 lost. The first four are tied. The average was the best of three blends, picked
  on practice.
- The move from text to icons is a pattern across runs, not a proven effect. Most lost text clicks took another close-up.
- The first three runs drew about 63% icon-shaped targets. `own3` drew 44%, won back 7 text targets and lost 2 icons.
- Practice gains did not carry over to Pro until `own3`.
- At least one of the first four is right on 235 of 324. Trusting the more confident of `click1` and `own1` gives 210.
- A click takes about 0.71 s in every version.

## Careful mode: rejected
Stock Holo read the three close-ups of the least trusted 60% of practice clicks. Every rule that let it overrule the
pointer scored lower on practice (282 to 308, against 310), so the fitted rule never asks it. On the unsure Pro clicks
its most confident answer was right 59 of 168 times; the pointer was right 108 times. An earlier estimate near 70% came
from rules tuned on the Pro slice itself.

## Not settled
- The MolmoPoint label fix was never tested alone: `eyes2` was stopped halfway to free the GPU.
- `own1` stopped at half its schedule, before its learning rate had decayed.
- The Pro slice has now been scored many times, so small differences on it mean little. The other 1,257 targets are unused.
- Click-100k states no licence. Settle that before releasing weights trained on it.
