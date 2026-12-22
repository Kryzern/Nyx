# Phases 8 and 9: tiles, close-ups, and what did not transfer

All ScreenSpot-Pro numbers below use the same fixed 324 targets (`subset(rows,5)`, chosen by a hash of
the example ID) unless a row says "half", which is every second one of those (162 targets).
One target is 0.3 points. Differences under about 5 points are within noise.

This slice has been looked at many times. Treat it as a development set: the final claim needs the other
1,257 targets, scored once.

## Design

1. **Look.** The whole screen plus overlapping 1344x768 tiles, each kept as cached model state.
2. **Propose.** A question runs over all tiles at once. Question words exchange information between tiles.
3. **Zoom.** Three distinct places are read again at 2x.
4. **Decide.** The same shared modules compare the three close-ups and click in one.

The image side is Holo-3.1-4B, frozen. Training only updates the question side (19.5M parameters) and the
pointer heads. The objective is the exact probability that the click lands in the box.

## Results

| Setup | Pro (324) | Notes |
|---|---:|---|
| Stock Holo 4B, one native look | 209 (64.5%) | median 2.33 s |
| Stock Holo 4B, 1.5x zoom on its own guess | 218 (67.3%) | two looks, over 3 s |
| Tile sharing, one look (`share1`) | 159 (49.1%) | |
| Same, plus close-ups, untrained on them (`zero`) | 193 (59.6%) | |
| Close-ups trained on 2,400 screens (`zoom1`) | 192 (59.3%) | practice rose 75.6 -> 83.4% |
| **Click-100k requests, 2,130 screens (`click1`)** | **215 (66.4%)** | 724 ms click; first look alone 51.9% |
| Stock Holo reading our first close-up | 212 (65.4%) | |
| Any of Holo's three close-up answers right | 247 (76.2%) | a ceiling, not a score |

Half set (162 targets):

| Setup | Hits |
|---|---:|
| `zoom1` | 97 (59.9%) |
| Stock Holo, one look | 110 (67.9%) |
| Stock Holo, own zoom | 113 (69.8%) |
| Three close-ups on one sheet, Holo clicks once | 109 (67.3%) |
| Same, plus Holo's own first guess | 112 (69.1%) |

## What we learned

- **Close-ups help before any training:** +10.5 points. The target is in one of the three 90.7% of the time.
- **GroundCUA practice did not transfer.** Practice gained 7.8 points and Pro gained nothing.
- **Wording is the likely reason.** On one- and two-word targets `zoom1` scores 69% against stock Holo's 59%.
  On three words or more it scores 57% against 65%. GroundCUA labels are nearly all one- or two-word names.
- **Combining models is not a shortcut.** The one-sheet comparison and a five-way vote stay within noise of
  stock Holo with zoom.
- **Holo's own digit confidence cannot choose between close-ups** (36.1%).

## Not established

- Whether tile sharing itself helps. The matched `--alone` control was stopped partway and must be rerun.
- Real task success. These are single clicks on still images.

## Better data (`click1`)

`phase9_click.py` keeps four parts of Click-100k: tutorial frames of professional apps, UI-Vision elements,
recorded Windows use and OmniACT desktop. It drops 76 examples whose screens look like ScreenSpot-Pro images
(difference hash) and near-copies of held-out screens. Training used 7,387 requests on 2,130 screens.

- Held-out requests: 51.2 -> 67.5% (160 targets). This check tracks Pro; the GroundCUA one did not.
- Pro: 43 targets fixed and 20 broken against `zoom1` (sign test p = 0.005).
- Text targets rose from 70.0 to 82.1%. **Icons stayed at 44.0% (59 of 134).**
- Requests of three words or more rose from 56.9 to 65.8%. Shorter ones stayed at 68.8%.

UI-Vision is a benchmark. Having trained on part of it, we cannot report a UI-Vision score.
Click-100k and the video-app set state no licence, and some labels were written by Claude. Check both before
releasing weights trained on them.

## What did not move icons

All from `click1`, on the same 160 held-out requests (108 right, 36 of 73 icon-shaped).

| Attempt | Held-out | Icon-shaped | Pro |
|---|---:|---:|---:|
| 30,672 video-app requests, 70% icons per visit (`icon1`, stopped halfway) | 98 | 33 | not scored |
| Clean icon labels only, 700 screens (`icon2`) | 106 | 37 | not scored |
| Closer third look, 336x192 window, no training | 115 | 39 | 214 against 215 |

- **The video-app boxes are unreliable.** In a sheet of 20 disagreements most boxes sat on the wrong control.
  The set is staged by `phase9_icons.py` but off by default.
- **The third look did not transfer.** It was the best of five variants on held-out requests, and on Pro it
  fixed 9 targets and broke 10.
- **Stock Holo on the same 134 Pro icons:** 61 in one look, 69 with zoom, 95 when handed a close crop around the
  target. Nyx-1 gets 59. On the 190 text targets Nyx-1 gets 156 and Holo 148 and 149.

**Combining both looks adds little** (`phase9_fuse.py`). Weights chosen on held-out practice give 218 of 324
against 215 for the normal click. That is within noise, so the click path is unchanged.

The earlier attempt, Holo rewriting names as requests (`phase9_words.py`), was stopped at 1,150 of 1,600
screens. Its halfway check had gone from 254 to 245 of 320, and it was never scored on Pro.

## Commands

```
python forge/phase8_data.py 7000 more
python forge/phase9_click.py
python forge/phase9_train.py click1 --click --screens 2130 --check 710 --init results/nyx_phase9/zoom1/best.pt
python forge/phase9_train.py click1 --bench --init results/nyx_phase9/click1/best.pt
python forge/phase9_icons.py
python forge/phase9_train.py icon2 --click --icons --screens 700 --check 350 --lr 5e-5 --init results/nyx_phase9/click1/best.pt
```
