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
one. Under 60% sure, or not running, Nyx uses Gemini's own point.
