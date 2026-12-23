# Phase 12: what limits the pointer, and new icons

The pointer to use is still `own3` from phase 11: 328 of 447 on practice, 219 of 324 (67.6%) on the ScreenSpot-Pro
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

## Tools

- `watch.py`: live page at http://127.0.0.1:8797. `--exam N` in `phase11_train.py` feeds it a fixed test of 152 practice
  clicks. The exam is for watching only and never picks a checkpoint.
- `--resume` continues a run from its last save. `--hard` learns mainly from likely misses. `--shares` sets the data mix.
