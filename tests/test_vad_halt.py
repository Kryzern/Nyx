import sys as _sys, pathlib as _pl  # code lives in nyx/, benchmarks in bench/, tests in tests/
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1] / _d) for _d in ("nyx", "bench", "tests") if str(_pl.Path(__file__).resolve().parents[1] / _d) not in _sys.path]
import unittest

import numpy as np

from os_events import SceneBus
from vad_halt import OnsetDetector, halt_on_speech, rms

RATE, BLOCK = 16000, 320          # slip.py: 16 kHz, 20 ms blocks
BLOCK_NS = 20_000_000


def noise(n, level, rng):
    return rng.normal(0, level, n)


def voice(n, level, rng, start=0):
    """Speech-like: a few harmonics with syllable-rate wobble, scaled to an RMS level."""
    t = (np.arange(n) + start) / RATE
    f0 = 140 + 20*np.sin(2*np.pi*3*t)
    phase = 2*np.pi*np.cumsum(f0)/RATE
    x = sum(np.sin(k*phase)/k for k in range(1, 6)) * (0.6 + 0.4*np.abs(np.sin(2*np.pi*4*t)))
    x = x / np.sqrt(np.mean(x**2)) * level
    return x + rng.normal(0, level*0.05, n)


def blocks(signal):
    pcm = np.clip(signal, -32768, 32767).astype(np.int16)
    return [pcm[i:i+BLOCK].tobytes() for i in range(0, len(pcm) - BLOCK + 1, BLOCK)]


class Feed:
    def __init__(self, **kwargs):
        self.t = 0
        self.det = OnsetDetector(clock=lambda: self.t, **kwargs)

    def run(self, mic_blocks, playback=None):
        """Feed mic blocks (and optional same-length playback blocks); return onset block indexes."""
        hits = []
        for i, block in enumerate(mic_blocks):
            if playback is not None:
                self.det.playback(playback[i], self.t)
            if self.det.mic(block, self.t):
                hits.append(i)
            self.t += BLOCK_NS
        return hits


class OnsetTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)

    def test_rms(self):
        self.assertAlmostEqual(rms(np.full(100, 1000, np.int16).tobytes()), 1000)
        self.assertEqual(rms(b""), 0.0)

    def test_quiet_room_never_fires_and_floor_adapts(self):
        f = Feed()
        self.assertEqual(f.run(blocks(noise(RATE*3, 80, self.rng))), [])
        self.assertLess(abs(f.det.floor - 80), 25)

    def test_onset_latency_and_one_onset_per_utterance(self):
        f = Feed()
        sig = np.concatenate([noise(RATE, 80, self.rng),                     # 1 s quiet
                              voice(RATE, 2500, self.rng) + noise(RATE, 80, self.rng),   # 1 s speech
                              noise(int(RATE*0.6), 80, self.rng),            # 600 ms pause
                              voice(RATE//2, 2500, self.rng) + noise(RATE//2, 80, self.rng)])
        hits = f.run(blocks(sig))
        self.assertEqual(len(hits), 2)
        first_ms = (hits[0] + 1) * 20 - 1000
        self.assertLessEqual(first_ms, 80)        # 60 ms of loud audio plus block rounding
        second_ms = (hits[1] + 1) * 20 - 2600
        self.assertLessEqual(second_ms, 80)

    def test_short_pause_inside_utterance_is_not_a_new_onset(self):
        f = Feed()
        speech = voice(RATE//2, 2500, self.rng)
        sig = np.concatenate([noise(RATE//2, 80, self.rng), speech, noise(int(RATE*0.2), 80, self.rng), speech])
        self.assertEqual(len(f.run(blocks(sig))), 1)

    def test_key_clicks_do_not_fire(self):
        f = Feed()
        sig = noise(RATE*2, 80, self.rng)
        for start in range(4000, len(sig) - 400, 3000):     # 20 ms knocks every ~190 ms
            sig[start:start+320] += self.rng.normal(0, 6000, 320)
        self.assertEqual(f.run(blocks(sig)), [])

    def test_own_voice_echo_does_not_fire(self):
        for coupling in (0.2, 0.6, 0.9):
            f = Feed()
            agent = voice(RATE*4, 3000, self.rng)
            delay = int(RATE*0.04)
            echo = np.concatenate([np.zeros(delay), agent[:-delay]]) * coupling + noise(RATE*4, 80, self.rng)
            hits = f.run(blocks(echo), playback=blocks(agent))
            late = [h for h in hits if h >= 25]          # allow learning in the first 0.5 s
            self.assertEqual(late, [], f"echo coupling {coupling} fired at {late}")

    def test_barge_in_over_playback_fires(self):
        f = Feed()
        agent = voice(RATE*4, 3000, self.rng)
        delay = int(RATE*0.04)
        echo = np.concatenate([np.zeros(delay), agent[:-delay]]) * 0.4
        user = np.zeros(RATE*4)
        user[RATE*2:RATE*3] = voice(RATE, 9000, self.rng, start=999)
        hits = f.run(blocks(echo + user + noise(RATE*4, 80, self.rng)), playback=blocks(agent))
        self.assertEqual(len([h for h in hits if h >= 25]), 1)
        self.assertLessEqual((hits[-1] + 1) * 20 - 2000, 100)

    def test_halt_on_speech_bumps_intent(self):
        bus = SceneBus()
        det = halt_on_speech(bus)
        stamp = bus.stamp()
        t = 0
        for block in blocks(np.concatenate([noise(RATE//2, 80, self.rng), voice(RATE//2, 3000, self.rng)])):
            det.mic(block, t)
            t += BLOCK_NS
        self.assertEqual(bus.check(stamp).reason, "intent")
        self.assertEqual(bus.events()[-1].kind, "override")


if __name__ == "__main__":
    unittest.main()
