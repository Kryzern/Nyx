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

## FP8 (`fast_fp8.py`, off by default)

Block-scaled FP8 multiplies for the frozen language layers, with one Triton kernel that scales, converts and packs
the inputs. Its output matches PyTorch's own reference packing bit for bit.

| Rows x in x out | BF16 | FP8 with packing |
|---|---:|---:|
| 960 x 2560 x 9216 | 0.600 ms | 0.155 ms |
| 960 x 9216 x 2560 | 0.547 ms | 0.200 ms |

- **Accuracy:** all 150 layers in FP8 score 152 of 247 held-out targets, against 155.
- **Real use:** a new screen takes 748 ms instead of 878 with the 72 MLP layers, 701 with all 150. A click takes
  690 and 668 ms instead of 745. Medians of three screens.
- **Training gets slower:** 4.2 to 4.5 seconds a screen for the MLP layers, against 4.0. For one close-up the GPU
  work falls from 207 to 149 ms, but Python needs 326 ms to launch it, up from 240. Launching is the limit now.
- **Gradients:** cosine match with BF16 is 0.99 for the MLP layers and 0.85 for all 150, so train with MLP only.

The close-up shape never changes, so recording the pass once as a CUDA graph should remove most of the launch time.
