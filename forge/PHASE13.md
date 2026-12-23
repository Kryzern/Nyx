# Phase 13: one nyx-1 that clicks and talks, inside Nyx (23 Dec)

Phase 12 ended with two copies of nyx-1, one for clicking and one for talking. This is one copy that does both, and a
switch that lets Nyx use it.

## One copy in FP8

All 32 language layers and the word table are block-scaled FP8 (`fast_fp8.py`), once in memory. Clicks, names and speech
read the same weights. `nyx1_one.py` holds it all; `python forge/nyx1_one.py` is a chat.

**What FP8 costs a click** (784 practice clicks, `phase13_fp8.py`): 513 right against 519 in BF16. On the 402 where both
answers were kept, FP8 gained 2 and lost 6.

| One RTX 5070 Ti | Two copies (Phase 12) | One copy |
|---|---:|---:|
| Weights loaded | 5.9 GB + 4.8 GB | 6.2 GB |
| Click by eye, 1080p | 1,614 ms | 1,341 ms |
| Click by name | 60 of 61, 222 ms | 60 of 61, 227 ms |
| Talking, eight prompts | 302-310 tokens a second | 218 (146-314) |
| First word | 70 ms | 62 ms |

PyTorch alone, one word at a time, was 13 tokens a second. Clicks land on the same spots while it talks: `quiet()` makes
speech wait between two rounds.

## How a round works

Two recorded CUDA graphs. The first takes back the words that were not kept and lets the helper (SpaceB-Lab's
Qwen3.5-4B-DFlash2, Apache 2.0) guess seven; the second runs nyx-1 over eight words at once. It keeps 3.1 a round, the
helper's own rate on this kind of text. A round is 13.5 ms.

- `fast_steps.py`: norms, rotary positions, the four-word filter, the gates and SwiGLU are single Triton programs. Tables
  with the same input are joined, so one multiply serves them; the layers' own tables are views of the joined ones.
- 2,414 GPU operations a round became 733, and 15.2 ms became 9.7.
- Chats under 96 tokens are read through the same recorded rounds, which cut the first word from 138 to 62 ms.
- Checked against the library one word at a time, fed the same words: 42 of 48 next words the same; the other six were
  ties or near ties (0 to 0.25 apart, where the two ways differ by up to 0.8 in FP8).

Mistakes worth remembering: fla's raw kernel walks memory directly, so a strided view is garbage after the first word;
`rope_deltas` keeps the last screenshot's offset for the next plain chat; this model's norms store weight minus one;
PyTorch copies the keys once per query head when it broadcasts a product (4.8 ms a round); a closure that still held the
first packed weights doubled memory.

## In Nyx

`nyx1_server.py` is a local door on 127.0.0.1:8799 (other programs on this PC only; requests from web pages are refused).
`nyx/nyx1_eye.py` asks it. It is **off** unless the bar's `/settings` row "nyx-1 eyes" is On, which loads it; Off frees
the memory. The row shows only where `results/nyx1.json` says how to run it.

When it is on, Gemini describes a thing with no name in a few words and gives a rough point, and nyx-1 finds the exact
one. When he is not running, or not sure enough, Nyx uses Gemini's own point. How sure he has to be:

| nyx-1's point against Gemini's | certainty needed | point used |
|---|---:|---|
| within 8 px | 60% | Gemini's (the finer one on tiny things) |
| within 160 px | 60% | nyx-1's |
| further away, or Gemini gave none | 90% | nyx-1's |

## Benchmarks (23 Dec, after the PC crash of 19:15, test monitor 3840x2160 at 150%)

**88 clicks in 14 web apps**, one FP8 copy, names first (`nyx1_tasks.py --one --names .6`): 81 of 88, the same as the
BF16 model with names. The PC crashed after 76; the other 12 ran after the restart.

**Nyx as a whole on tools without names** (`toolbench.py`: JS Paint, miniPaint, Method Draw, GeoGebra), the 23 steps all
three versions have, one run each:

| | first click right | ended on the right tool | never clicked | median time |
|---|---:|---:|---:|---:|
| before 23 Dec | 10 | 9 | 9 | 6.3 s |
| today's fixes, nyx-1 off | 19 | 15 | 0 | 6.4 s |
| today's fixes, nyx-1 on | 20 | 21 | 0 | 8.3 s |

So most of the gain is from the fixes in Nyx; nyx-1 mainly keeps it on the right tool, for about 2 s more a step.
Piskel is not in the table: with nyx-1 on it was 7 of 8 before the restart comparison, and its tools could not be read
afterwards in either arm (`GONE`), cause not looked into. The nyx-1 rows were run with "same point" at 20 px for most
apps and 8 px for JS Paint and GeoGebra.

**Plain coloured shapes** (`clickgym.py`, icon, canvas, tiny; the 15 shapes both ran): 12 with nyx-1, 12 without. The misses are
Gemini naming the wrong shape (a diamond as a "triangle"), and nyx-1 then looks for the wrong thing.

nyx-1 alone on the same kind of pages: canvas 13 of 14, icons 12 of 14, under 16 px 8 of 14. His points lean about 6 px
left there, but not on the 784 practice clicks (shifting those gains 2 at best), so nothing is corrected.

**Normal tasks**: after the dropdown fixes the contact form passed 6 of 6 with nyx-1 off and 4 of 4 with it on, the
resume form 4 of 4 with it on. The shop and the invoice sum passed 2 of 2 with it on.

## Nyx bugs found by these runs, all behind switches

- A small named box was refused as "the whole page" (`SLIP_SMALL_SURFACE`).
- "Done" was accepted when every action had been refused (`SLIP_REFUSED_DONE`).
- Web markup inside a control's name (`SLIP_PLAIN_NAMES`).
- A choice typed into a dropdown was lost: Chrome lists the options only while the list is open, so the check for "is this
  one of them" said no. Typed choices now go to the picker, which opens the list and looks (`SLIP_PICK_TYPED`).
- A plain dropdown counted as a search box, so the next click landed on an option of the open list, "2-3" instead of
  "4-6"; this also failed one release run (`SLIP_CMB_TEXT`).

Still open: Gemini sometimes repeats a finished act, and a second click un-ticks a checkbox. In background mode Nyx cannot
raise a window that another one covers. Six test files call `unittest.main()` halfway, so run them as modules
(`python -m unittest test_v2_stream` in `tests/`): 18 tests there have failed since before 23 Dec.
