"""Single-worker frame selection for Gemini Live."""
import time

import cv2

from desktop import Desktop


class StreamCapture:
    def __init__(self):
        self.last = None
        self.last_sent = None

    @staticmethod
    def sample(image):
        h, w = image.shape[:2]
        return cv2.resize(image, (max(1, w//8), max(1, h//8)), interpolation=cv2.INTER_AREA)

    @staticmethod
    def changes(a, b):
        diff = cv2.absdiff(a, b)
        gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        return (gray > 12).mean()

    def capture(self, desk, now, *, detail=False, follow=False, deadline=None):
        frame = desk.pixels()
        sample = self.sample(frame)
        comparable = self.last is not None and sample.shape == self.last.shape
        if follow and comparable and deadline is not None:
            frame, sample = self._settle(desk, frame, sample, deadline)
        if not detail and comparable:
            age = now-self.last_sent
            if age < 5 and cv2.norm(self.last, sample, cv2.NORM_INF) == 0:
                return None
            if age < 2 and self.changes(self.last, sample) < .0006:
                return None
        # Keep only a reduced, independent buffer. Decision images are never reused.
        self.last = sample
        self.last_sent = now
        if detail:
            return Desktop.jpeg(frame)
        h, w = frame.shape[:2]
        if w > 1720:
            frame = cv2.resize(frame, (1720, round(h*1720/w)), interpolation=cv2.INTER_AREA)
        return Desktop.jpeg(frame, 78)

    def _settle(self, desk, frame, current, deadline):
        # Only accelerate large transitions. A cursor, caret or clock alone
        # should not release the normal delay for a small control update.
        previous = None
        while not desk.stop.is_set():
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            if (previous is not None and self.changes(self.last, current) >= .006
                    and self.changes(previous, current) < .0005):
                break
            previous = current
            desk.stop.wait(min(.016, remaining))
            frame = desk.pixels()
            current = self.sample(frame)
        return frame, current
