"""Speech-onset halt for the interruption loop. Energy only: no model, no GPU, no network.

slip.py streams 16 kHz int16 mono mic audio in 20 ms blocks and plays Gemini Live's
24 kHz voice through the speakers. OnsetDetector watches the mic and calls on_onset
(normally SceneBus.halt) as soon as the user starts talking, so queued input freezes
before any cloud round trip.

- Noise floor: slow average of quiet blocks; speech must exceed floor * ratio and min_rms.
- Onset needs onset_ms of continuous loud audio (key clicks and knocks are shorter).
- Hangover: one utterance gives one onset; a new onset needs hangover_ms of quiet.
- Echo guard: playback blocks are fed in too. The detector learns how loud the agent's
  own voice comes back through the mic (coupling) and, while it is playing, requires
  speech to beat that echo by echo_margin. Talking over the agent still halts it.

Threshold tuning is a hypothesis until measured on real laptops (see test_vad_halt.py
for the synthetic cases). The mic is never opened here.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable
from time import perf_counter_ns

import numpy as np


def rms(pcm) -> float:
    a = np.frombuffer(pcm, np.int16) if isinstance(pcm, (bytes, bytearray, memoryview)) else np.asarray(pcm)
    return float(np.sqrt(np.mean(a.astype(np.float64)**2))) if a.size else 0.0


class OnsetDetector:
    def __init__(self, on_onset: Callable[[int], None] | None = None, *, rate: int = 16000,
                 playback_rate: int = 24000, min_rms: float = 300, ratio: float = 3.0,
                 onset_ms: float = 60, hangover_ms: float = 400, echo_window_ms: float = 300,
                 echo_margin: float = 2.5, coupling: float = 0.3, clock: Callable[[], int] = perf_counter_ns):
        self.on_onset = on_onset
        self.rate, self.playback_rate = rate, playback_rate
        self.min_rms, self.ratio = min_rms, ratio
        self.onset_ns, self.hangover_ns = int(onset_ms*1e6), int(hangover_ms*1e6)
        self.echo_window_ns, self.echo_margin = int(echo_window_ms*1e6), echo_margin
        self.clock = clock
        self.floor = min_rms / ratio
        self.coupling = coupling
        self._ratios: deque[float] = deque(maxlen=150)
        self._playback: deque[tuple[int, float]] = deque()
        self._loud_ns = 0          # continuous loud time so far
        self._quiet_ns = 0         # continuous quiet time since the last onset
        self._speaking = False     # inside an utterance (after onset, before hangover)
        self.onsets: list[int] = []

    # ------------------------------------------------------------ playback
    def playback(self, pcm, ts: int | None = None) -> None:
        """Feed every chunk sent to the speakers (24 kHz int16)."""
        ts = self.clock() if ts is None else ts
        self._playback.append((ts, rms(pcm)))
        self._trim(ts)

    def _trim(self, now: int) -> None:
        while self._playback and now - self._playback[0][0] > self.echo_window_ns:
            self._playback.popleft()

    def playback_level(self, now: int) -> float:
        self._trim(now)
        return max((level for _, level in self._playback), default=0.0)

    # ------------------------------------------------------------ mic
    def threshold(self, now: int) -> float:
        base = max(self.min_rms, self.floor * self.ratio)
        echo = self.coupling * self.playback_level(now) * self.echo_margin
        return max(base, echo)

    def mic(self, pcm, ts: int | None = None) -> bool:
        """Feed one mic block. Returns True if this block completed a speech onset."""
        ts = self.clock() if ts is None else ts
        samples = len(pcm) // 2 if isinstance(pcm, (bytes, bytearray, memoryview)) else len(pcm)
        dur = int(samples * 1e9 / self.rate)
        level = rms(pcm)
        played = self.playback_level(ts)
        loud = level > self.threshold(ts)
        if played > self.min_rms:
            # Learn echo coupling from every playback block. The agent's voice is in the mic
            # for most of the playback, a barge-in only briefly, so the median tracks echo.
            # Until 20 blocks are seen, the default coupling may cause a false halt: that
            # errs toward stopping, never toward acting.
            self._ratios.append(level / played)
            if len(self._ratios) >= 20:
                self.coupling = float(np.median(self._ratios))
                loud = level > self.threshold(ts)
        if loud:
            self._loud_ns += dur
            self._quiet_ns = 0
        else:
            self._loud_ns = 0
            self._quiet_ns += dur
            if played <= self.min_rms:
                self.floor += 0.05 * (level - self.floor)
            if self._speaking and self._quiet_ns >= self.hangover_ns:
                self._speaking = False
        if loud and not self._speaking and self._loud_ns >= self.onset_ns:
            self._speaking = True
            self.onsets.append(ts)
            if self.on_onset:
                self.on_onset(ts)
            return True
        return False


def halt_on_speech(bus, **kwargs) -> OnsetDetector:
    """Detector wired to a SceneBus: speech onset bumps the intent generation."""
    return OnsetDetector(lambda ts: bus.halt("speech", ts), **kwargs)
