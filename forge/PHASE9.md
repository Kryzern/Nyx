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

## Request-style labels

`phase9_words.py` shows Holo a crop with the element outlined and asks for the request a person would make.
Boxes never change. Three quarters of training labels use the request and the rest keep the interface name.
Checks now use requests too, on the same 40 held-out screens.

## Commands

```
python forge/phase8_data.py 7000 more
python forge/phase9_words.py held --held --labels 8 --group 10
python forge/phase9_words.py ask1 --screens 1650
python forge/phase9_train.py ask1 --words ask1 --screens 1600 --init results/nyx_phase9/zoom1/best.pt
python forge/phase9_train.py ask1 --bench --init results/nyx_phase9/ask1/best.pt
```
