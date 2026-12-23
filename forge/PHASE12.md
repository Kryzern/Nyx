# Phase 12: what limits the pointer, and new icons

The pointer to use is still `own3` from phase 11: 328 of 447 on practice, 191 of 337 on big screens, 219 of 324 (67.6%) on the ScreenSpot-Pro
development slice. That slice has been looked at many times. 1,257 other targets stay unused for one final score.

## Can it learn what it misses? Yes

30 practice screens reduced to the 38 clicks `own3` got wrong, trained eight times over (`phase12_memory.py`).
Rounds are counted from 0 and measured before each update.

| What trains | Round 0 | Round 3 | Round 7 |
|---|---:|---:|---:|
| Second-look modules and close-up branches, as in phase 11 | 9 | 35 | 37 |
| The same plus the image encoder (`sight_pointer.py`) | 11 | 34 | 36 |
| The same plus rank-64 branches on every projection | 12 | 32 | 34 |

Nothing in the model stops it from learning these. The problem is carrying lessons over to new screens.

## Runs

| Model | Practice /447 | Pro /324 | Icons /134 | Text /190 |
|---|---:|---:|---:|---:|
| **`own3`** | 328 | **219** | 64 | 155 |
| `hard1`: 2,400 screens, mostly clicks it was likely to miss | 330 | 217 | 69 | 148 |
| `hard1` and `own3` averaged | 329 | | | |
| `own4` and `own3` averaged | 326 | | | |
| all three averaged | **331** | 214 | 65 | 149 |
| `wide1`: stopped at 300 of 1,800, quick exam 112 -> 105 of 152 | | | | |

- **A practice lead of one to three clicks does not predict Pro.**
- Over `click1`, `own1`, `own2`, `own3` and `hard1`, 181 Pro targets are right every time and 84 never. 65 of the 84 are icons.
  Everything any of the five gets right adds up to 240 (74%).

## New icon data (`phase12_icons.py`)

LibreOffice, FreeCAD, Krita and QGIS publish their icons and the command name for each. 2,576 commands, drawn as
toolbars, ribbons and side palettes by a headless browser, with the button's own rectangle as the box.
Kept: 1,060 screens, 79,143 targets. Dropped: 54 screens near a test or held-out screen, and all Krita screens, which
the first batch drew in the wrong ink (fixed in the code, not redrawn). Icon sets of programs known to be in
ScreenSpot-Pro were not fetched. The icons keep their own licences: check them before a release.

`glyph1` (1,600 screens, a third of them these): practice 325, not scored on Pro.

## Finding, not knowing: large screens

Handed the same 672x384 crops that hold the target, `own3` gets 249 of 324 Pro targets and stock Holo 255. By itself
`own3` gets 219. So 30 targets are lost while looking for the place, against 6 in total to Holo's reading.
These are ceilings: the label chose the crop. Icons 84 against 95, text 165 against 160.

| | Screens over 4 megapixels |
|---|---:|
| Pro development slice | 60% |
| Phase 11 training mix | 2% |
| The 447 practice clicks | 0% |

The same practice clicks for `own3` (`phase12_big.py`, 152 of them):

| Screen | Right | First look right | Right close-up picked |
|---|---:|---:|---:|
| As it is | 110 | 61.2% | 89.5% |
| Doubled in size | 106 | 65.8% | 82.9% |
| One window of a 4K desktop | 92 | 43.4% | 69.7% |

Size alone costs little; other programs in view cost a lot. Some of that may be a second control with the same name.
`big` in `checks` is stricter: 337 of the clicks on 109 large desktops, only where no other window's known labels
share an important word. `own3` gets 191 (56.7%), so 519 of 784 together is the mark to beat.

`phase12_large.py` builds the training side: 1,050 desktops, 595 icon screens and 853 MolmoPoint pages drawn at up to 5K.

### What was tried on large screens

| | Small /447 | Big /337 | Together /784 |
|---|---:|---:|---:|
| `own3` | 328 | 191 | **519** |
| `big1`: close-ups only, stopped at 800 of 1,600 screens | 317 | 193 | 510 |
| `scan1`: first look only, 1,200 screens | 316 | 194 | 510 |

Neither beat the mark, so neither was scored on Pro.

- `scan1` puts the target in its three places more often on big screens (92.9% against 89.0%; on every third screen
  94, 95, 98, 98, 101 of 107 from start to finish) but hand-drawn icons fell to 41 of 87.
- Five close-ups instead of three: `own3` gets 199 of 337 instead of 191, at 1,185 ms a click instead of 754.
- Handed a crop on the target, Holo gets 255 of 324 on the Pro slice and Nyx 249 at 2x; 224 and 181 at native scale.
  Nyx's second look only ever trained on 2x crops.
- `big1` ran out of memory twice. Doubled pages reached 10,240 x 5,760. Nothing over 15 megapixels is trained on now,
  and `_merge` frees each part as it joins it.

`phase12_both.py` trains both looks together, with the close-ups practising on what the learning scan proposes.
`both1` was stopped at its first check, 1,500 of 6,000 screens: 315 small, 190 big, 505 together.

### One stage at a time

Where `own3` loses its 105 Pro clicks: 29 in none of the three places, 35 in the wrong place, 41 in the right place but
on the wrong spot. Handed the right 2x crop every time it still gets only 249 of 324, and 85% needs 276, so reading small
targets has to improve as well as finding and choosing.

- **Trusting the first place more** (no training): nothing. On Pro it would gain about 13 and lose 12.
- **A trained chooser** on frozen features (`phase12_pick.py`): about +5 on practice with 478 training questions, about
  +3 with 1,614. Set aside.
- **Sharper close-ups, untrained** (`phase12_sharp.py`, 260 practice clicks, 174 right now): handed the target, 198 at 2x,
  204 at 3x and 211 at 4x. As a real third look around his own click: 168, 174 and 175, fixing 9 and breaking 8 at 4x.
- **A trained third look** (`phase12_third.py`): 4x, with its own copy of the question side, so the first two looks
  cannot change. `third1` was stopped at 975 of 1,800 screens; at 600 it was 277 of 402 against 279 without it.

## Real web apps

`bench/nyx1_tasks.py`: a headless browser, plain instructions, every click nyx-1's own from pixels alone. The steps are
given to it, so this measures clicking and not planning. `bench/nyx1_watch.py` shows a run live on port 8798.

| `own3` | Right on the first try | Tasks with no mistake |
|---|---:|---:|
| Nine apps | 44 of 53 | 3 of 9 |
| Five more apps, written later | 29 of 35 | not run without retries |

**Checking itself and retrying once** (`nyx1_judge.py`) did not help on the five later apps: 26 of 35 instead of 29. It
fixed 1 click and spoiled 4 right ones by doubting them. The checker itself held up: it doubted 11 of 13 bad clicks and 5
of 30 good ones. Its line was set on the first nine apps. What failed is the second guess, so use the doubt to ask for
help rather than to click again.

**With the accessibility tree** (`--names .6`, `Named` in `nyx1_judge.py`): the 4B reads the list of control names and
picks one by number, or says none fits. When it is under 60% sure, the pointer answers from pixels. The 60% was set on the
nine apps.

| Right on the first try | Pixels only | Names, then pixels |
|---|---:|---:|
| Nine apps | 44 of 53 | 50 of 53 |
| Five later apps | 29 of 35 | 31 of 35 |
| Together | 73 of 88 (83%) | 81 of 88 (92%) |

By name 57 of 58, median 343 ms; by eye 24 of 30, 1,927 ms, name list included. The tree itself took about 30 ms in most
apps and up to 1 s on Wikipedia. JS Paint, miniPaint, Method Draw and GeoGebra give no names for most of their tools. Peak
memory was 10.0 GB. The test can only use controls whose name the page holds somewhere, which favours names a little.

Reading the name list once, with exact names settled without the model, cut a click by name from 343 to 222 ms and all
clicks from 416 to 254 ms (medians), still 81 of 88.

## Talking (`nyx1_talk.py`)

The click branches are attached only during a click, so speech comes from Holo with the merged Phase 4B adapter. That is
exported to llama.cpp (build 12675) at 5 bits with an importance matrix, plus the public DFlash2 helper for Qwen3.5-4B
(Apache 2.0). Files are in `D:/nyx_data/talk`; they need remaking only if the backbone changes. Eight prompts, greedy:

| | Tokens a second | Mean KL from BF16 | Same top word |
|---|---:|---:|---:|
| PyTorch, BF16 | 13 | | |
| 8-bit, helper | 279 | 0.0015 | 98.0% |
| **5-bit, helper** | **302-310** | 0.0095 | 94.9% |
| 4-bit calibrated, helper | 332 | 0.0315 | 91.7% |
| 5-bit alone | 180 | | |

First word in about 70 ms. Both halves on one 16 GB card, four screens: a click by eye takes 1,614 ms alone, 1,631 with the
talker loaded and 1,659 while it talks, because `Talk.quiet()` stops speech for a click and carries on afterwards. Spots are
identical. Total use is 15.3 GB, which leaves no room for a game or another model. `repack` freed about 1 GB of gaps left by
loading. Letting the 5-bit engine pick by name instead scored 52 of 54 and left more to vision (60 of 61 in BF16), so it does not.

## Tools

- `watch.py`: live page at http://127.0.0.1:8797. `--exam N` in `phase11_train.py` feeds it a fixed test of 152 practice
  clicks. The exam is for watching only and never picks a checkpoint.
- `--resume` continues a run from its last save. `--hard` learns mainly from likely misses. `--shares` sets the data mix.
