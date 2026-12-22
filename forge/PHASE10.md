# Phase 10: new data, trainable close-up reading, faster trials

No new best. `click1` from phase 9 is still the pointer to use (215 of 324 on the ScreenSpot-Pro development slice).

## First trial (`eyes1`): worse

500 screens and 1,608 targets from five sources, training the close-up branches and the shared heads together.
Held-out hits out of 247 went 154, 144, 139, so it was not scored on Pro. Swapping parts afterwards:

| Shared heads | Close-up branches | Held-out |
|---|---|---:|
| old | old | 154 |
| old | new | 154 |
| new | old | 147 |
| new | new | 139 |

The close-up branches did no harm alone. The shared heads got worse on the new mix. Label faults, from sheets of 20:

- OS-Atlas: about 6 of 20 names cannot be answered from the screen. No longer in the mix.
- MolmoPoint: many boxes cover only a glyph or word inside a button. `phase10_boxes.mjs` renders each page's own
  HTML offline and takes the whole control. 146,114 of 227,599 labels matched; 53,734 grew by more than half.
  Unmatched labels are dropped. Every page is marked as written by Claude Sonnet: check terms before a release.
- DeskForge and Screen2AX looked sound, about 1 fault in 40.

`--lock` now trains only the close-up branches. It has not been tried yet.

## Speed

RTX 5070 Ti, seconds per training screen, means of three or four screens.

| Version | Seconds |
|---|---:|
| Full training, as in `eyes1` | 6.9 |
| `--lock` | 5.9 |
| Memory-efficient attention instead of the full-precision fallback | 5.7 |
| Close-up activations kept, one close-up at a time | 5.1 |
| Saved wrong guesses, overview only, word table on the CPU | 4.0 |

- The first run on new data still works out the wrong guesses, at about 6.4 seconds. They are saved per checkpoint.
- The fast path scores 155 of 247 held-out targets against 154, so answers are preserved.
- Two questions at once saves 0.14 seconds but peaks at 13.1 GB. Batching the vision encoder gains nothing.
