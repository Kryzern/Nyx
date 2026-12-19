import sys as _sys, pathlib as _pl  # code lives in nyx/, benchmarks in bench/, tests in tests/
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1] / _d) for _d in ("nyx", "bench", "tests") if str(_pl.Path(__file__).resolve().parents[1] / _d) not in _sys.path]
import sys
import threading
import time
import unittest

from os_events import SceneBus, Stamp, contains, intersects


class FakeClock:
    def __init__(self):
        self.ns = 1_000_000_000

    def __call__(self):
        return self.ns

    def ms(self, n):
        self.ns += int(n*1e6)


class BusTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.bus = SceneBus(self.clock)

    def test_geometry_half_open(self):
        self.assertFalse(intersects((0, 0, 10, 10), (10, 0, 20, 10)))
        self.assertTrue(intersects((0, 0, 10, 10), (9, 9, 20, 20)))
        self.assertTrue(contains((0, 0, 10, 10), (0, 0, 10, 10)))
        self.assertFalse(contains((0, 0, 10, 10), (0, 0, 11, 10)))

    def test_in_region_change_is_evidence_not_surprise(self):
        self.bus.expect((100, 100, 200, 200), root=1)
        stamp = self.bus.stamp()
        self.clock.ms(5)
        self.bus.feed_dirty([(120, 120, 140, 130)])
        self.assertTrue(self.bus.check(stamp).ok)
        self.assertTrue(self.bus.evidence(stamp.timestamp_ns))

    def test_out_of_region_change_invalidates(self):
        self.bus.expect((100, 100, 200, 200))
        stamp = self.bus.stamp()
        self.bus.feed_dirty([(120, 120, 140, 130), (500, 500, 510, 510)])
        self.assertEqual(self.bus.check(stamp).reason, "scene")

    def test_no_expectation_means_any_change_is_surprise(self):
        stamp = self.bus.stamp()
        self.bus.feed_dirty([(1, 1, 2, 2)])
        self.assertEqual(self.bus.check(stamp).reason, "scene")
        self.assertFalse(self.bus.evidence(stamp.timestamp_ns))

    def test_delayed_dialog_invalidates_after_evidence(self):
        # The expected change lands, then a dialog appears 1.5 s later: queued steps die.
        self.bus.expect((0, 0, 50, 50), root=7)
        stamp = self.bus.stamp()
        self.bus.feed_dirty([(10, 10, 20, 20)])
        self.assertTrue(self.bus.check(stamp).ok)
        self.clock.ms(1500)
        self.bus.feed_window(99, root=99)
        self.assertEqual(self.bus.check(stamp).reason, "scene")

    def test_foreground_back_to_expected_root_is_not_surprise(self):
        self.bus.expect(None, root=7)
        stamp = self.bus.stamp()
        self.bus.feed_window(7, foreground=True, root=7)
        self.bus.feed_focus(70, root=7)
        self.assertTrue(self.bus.check(stamp).ok)
        self.bus.feed_focus(80, root=8)
        self.assertEqual(self.bus.check(stamp).reason, "scene")

    def test_override_and_halt_bump_intent(self):
        for fire in (lambda: self.bus.feed_override("mouse"), lambda: self.bus.halt("vad")):
            stamp = self.bus.stamp()
            fire()
            self.assertEqual(self.bus.check(stamp).reason, "intent")
        self.assertEqual(self.bus.ids, (0, 2))
        self.assertEqual([e.kind for e in self.bus.events()], ["override", "override"])

    def test_late_reply_with_old_stamp_is_rejected(self):
        stamp = self.bus.stamp()
        self.bus.halt("typed correction")
        late = Stamp(stamp.scene_id, stamp.intent_id, stamp.timestamp_ns)
        self.assertFalse(self.bus.check(late).ok)

    def test_capture_lost_and_require_capture(self):
        self.bus.set_capturing(True)
        stamp = self.bus.stamp()
        self.assertTrue(self.bus.check(stamp, require_capture=True).ok)
        self.bus.feed_capture_lost()
        self.assertEqual(self.bus.check(stamp).reason, "scene")
        self.assertEqual(self.bus.check(self.bus.stamp(), require_capture=True).reason, "no_capture")

    def test_target_recheck(self):
        stamp = self.bus.stamp()
        self.assertEqual(self.bus.check(stamp, target_ok=lambda: False).reason, "target")

    def test_caret_and_masks_are_ignored(self):
        stamp = self.bus.stamp()
        self.bus.feed_dirty([(100, 100, 102, 118)], caret=(100, 100, 101, 117))
        self.bus.mask([(0, 0, 50, 20)])
        self.bus.feed_dirty([(10, 2, 40, 18)])
        self.assertTrue(self.bus.check(stamp).ok)
        self.assertEqual(self.bus.events(), [])

    def test_scope_ignores_other_windows(self):
        self.bus.scope((0, 0, 800, 600))
        stamp = self.bus.stamp()
        self.bus.feed_dirty([(1000, 0, 1100, 50)])
        self.assertTrue(self.bus.check(stamp).ok)
        self.bus.feed_dirty([(790, 590, 900, 700)])  # popup overlapping the target window
        self.assertEqual(self.bus.check(stamp).reason, "scene")

    def test_learn_ambient_masks_repeating_rects_only(self):
        t0 = self.clock()
        for _ in range(6):
            self.bus.feed_dirty([(0, 0, 10, 10)])
        self.bus.feed_dirty([(50, 50, 60, 60)])
        masks = self.bus.learn_ambient(t0, min_hits=5)
        self.assertEqual(masks, ((-2, -2, 12, 12),))
        self.clock.ms(1)
        stamp = self.bus.stamp()
        self.bus.feed_dirty([(0, 0, 10, 10)])
        self.assertTrue(self.bus.check(stamp).ok)
        # A masked region can never supply evidence.
        self.bus.expect((0, 0, 10, 10))
        self.assertFalse(self.bus.evidence(stamp.timestamp_ns))

    def test_slow_physical_drift_still_overrides(self):
        from os_events import DriftGate
        gate = DriftGate(3)
        fired = [gate.moved((100 + i, 200)) for i in range(7)]   # 1 px per event
        self.assertEqual(fired, [False, False, False, True, False, False, True])
        self.assertFalse(DriftGate(3).moved((5, 5)))              # first event only sets the anchor

    def test_to_desktop_rotations(self):
        from os_events import to_desktop
        w, h = 1080, 1920                                  # portrait desktop
        sw, sh = h, w                                      # native landscape surface
        for rot in (2, 4):
            self.assertEqual(to_desktop((0, 0, sw, sh), rot, (w, h)), (0, 0, w, h))
            box = to_desktop((100, 200, 400, 260), rot, (w, h))
            self.assertEqual((box[2]-box[0]) * (box[3]-box[1]), 300 * 60)
            self.assertTrue(0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h)
        self.assertEqual(to_desktop((0, 0, 10, 10), 3, (100, 50)), (90, 40, 100, 50))
        self.assertEqual(to_desktop((5, 6, 7, 8), 1, (100, 50)), (5, 6, 7, 8))
        self.assertEqual(to_desktop((5, 6, 7, 8), 0, (100, 50)), (5, 6, 7, 8))   # unspecified
        # 270: native top-left lands at desktop bottom-left (checked live on a 270 display)
        self.assertEqual(to_desktop((0, 0, 10, 10), 4, (w, h)), (0, h - 10, 10, h))

    def test_whole_display_rect_is_not_evidence(self):
        bus = SceneBus()
        region = (100, 100, 160, 160)
        bus.expect(region)
        since = bus.clock()
        before = bus.ids[0]
        bus.feed_dirty([(0, 0, 1080, 1920)])            # DXGI "everything changed"
        self.assertFalse(bus.evidence(since))
        self.assertGreater(bus.ids[0], before)          # but it is still a surprise: observe
        bus.feed_dirty([(90, 90, 200, 200)])            # a repaint around the region is fine
        self.assertTrue(bus.evidence(since))

    def test_override_event_carries_the_new_intent(self):
        bus = SceneBus()
        seen = []
        bus.subscribe(seen.append)
        before = bus.stamp()
        bus.feed_override("key")
        after = bus.stamp()
        self.assertEqual(seen[-1].intent_id, after.intent_id)
        self.assertLess(before.intent_id, seen[-1].intent_id)

    def test_only_presses_take_over(self):
        from os_events import is_takeover
        self.assertTrue(is_takeover("key", 0x0100))       # WM_KEYDOWN
        self.assertTrue(is_takeover("key", 0x0104))       # WM_SYSKEYDOWN
        self.assertFalse(is_takeover("key", 0x0101))      # WM_KEYUP: Enter release after sending
        self.assertFalse(is_takeover("key", 0x0105))      # WM_SYSKEYUP
        self.assertTrue(is_takeover("mouse", 0x0201))     # left down
        self.assertFalse(is_takeover("mouse", 0x0202))    # left up
        self.assertTrue(is_takeover("mouse", 0x020A))     # wheel

    def test_pick_output(self):
        from os_events import pick_output
        primary, right = (0, 0, 1920, 1080), (1920, 0, 3840, 1080)
        self.assertTrue(pick_output(None, 0, primary))
        self.assertFalse(pick_output(None, 1, right))
        self.assertTrue(pick_output(1, 1, right))
        self.assertTrue(pick_output((2000, 500), 1, right))
        self.assertFalse(pick_output((2000, 500), 0, primary))
        self.assertTrue(pick_output((-100, 10), 2, (-1280, 0, 0, 1024)))   # display left of primary

    def test_decoration_windows_are_not_surprises(self):
        from os_events import WS_EX_NOACTIVATE, WS_EX_TRANSPARENT, is_surprise_window
        self.assertFalse(is_surprise_window("tooltips_class32", 0))
        self.assertFalse(is_surprise_window("SysShadow", 0))
        self.assertFalse(is_surprise_window("Overlay", WS_EX_TRANSPARENT | WS_EX_NOACTIVATE))
        self.assertTrue(is_surprise_window("#32768", 0))      # menus still count
        self.assertTrue(is_surprise_window("#32770", 0))      # dialogs still count
        self.assertTrue(is_surprise_window("Overlay", WS_EX_TRANSPARENT))

    def test_events_follow_contract(self):
        self.bus.feed_dirty([(1, 2, 3, 4)], ts=5)
        event, = self.bus.events()
        self.assertEqual((event.timestamp_ns, event.kind, event.scene_id, event.intent_id, event.rects),
                         (5, "dirty", 1, 0, ((1, 2, 3, 4),)))

    def test_bad_subscriber_does_not_break_feed(self):
        self.bus.subscribe(lambda e: 1/0)
        seen = []
        self.bus.subscribe(seen.append)
        self.bus.halt()
        self.assertEqual(len(seen), 1)


class WaitTests(unittest.TestCase):
    """Real clock: quiet means observe, ceiling means observe, neither means act."""

    def test_settled_and_ceiling(self):
        bus = SceneBus()
        self.assertEqual(bus.wait_settled(20, 500), "settled")
        stop = threading.Event()

        def noise():
            while not stop.is_set():
                bus.feed_dirty([(0, 0, 5, 5)])
                time.sleep(0.005)
        t = threading.Thread(target=noise)
        t.start()
        try:
            start = time.perf_counter()
            self.assertEqual(bus.wait_settled(50, 150), "ceiling")
            self.assertLess(time.perf_counter() - start, 0.5)
        finally:
            stop.set()
            t.join()

    def test_region_settles_while_desktop_is_busy(self):
        bus = SceneBus()
        bus.expect((0, 0, 2000, 2000))          # keep elsewhere-noise from mattering to the scene
        stop = threading.Event()

        def elsewhere():
            while not stop.is_set():
                bus.feed_dirty([(900, 900, 950, 950)])
                time.sleep(0.005)
        t = threading.Thread(target=elsewhere)
        t.start()
        try:
            start = time.perf_counter()
            self.assertEqual(bus.wait_settled(40, 400, region=(0, 0, 100, 100)), "settled")
            self.assertLess(time.perf_counter() - start, 0.2)
            self.assertEqual(bus.wait_settled(40, 120), "ceiling")
            self.assertEqual(bus.wait_settled(40, 120, region=(890, 890, 960, 960)), "ceiling")
        finally:
            stop.set()
            t.join()

    def test_wait_evidence(self):
        bus = SceneBus()
        bus.expect((0, 0, 10, 10))
        since = bus.stamp().timestamp_ns
        threading.Timer(0.03, bus.feed_dirty, [[(1, 1, 2, 2)]]).start()
        self.assertTrue(bus.wait_evidence(since, 1000))
        self.assertFalse(bus.wait_evidence(bus.stamp().timestamp_ns + 10**12, 30))


@unittest.skipUnless(sys.platform == "win32", "Windows only")
class NativeSmokeTests(unittest.TestCase):
    """Passive: starts and stops real sources. Injects nothing, opens no windows."""

    def test_winevent_hooks_start_and_stop(self):
        from os_events import HookThread
        hooks = HookThread(SceneBus(), winevents=True, overrides=False).start()
        hooks.stop()

    def test_dirty_rect_source_reads_frames(self):
        from os_events import DirtyRectSource
        bus = SceneBus()
        try:
            source = DirtyRectSource(bus).start()
        except OSError as exc:  # no desktop session, RDP without DDA, secure desktop
            self.skipTest(str(exc))
        try:
            time.sleep(0.3)
        finally:
            source.stop()
        self.assertFalse(bus._capturing)


if __name__ == "__main__":
    unittest.main()


class FullFrameResolverTests(unittest.TestCase):
    def _source(self, resolver):
        from os_events import DirtyRectSource
        src = DirtyRectSource.__new__(DirtyRectSource)
        src.bus = SceneBus()
        src.bounds = (0, 0, 1000, 800)
        src.resolve_full = resolver
        src.resolved = 0
        return src

    def test_whole_display_replaced_by_resolved_rects_inside_scope(self):
        src = self._source(lambda scope: [(10, 10, 26, 26)])
        src.bus.scope((0, 0, 400, 400))
        self.assertEqual(src._resolve([(0, 0, 1000, 800), (5, 5, 6, 6)]), [(5, 5, 6, 6), (10, 10, 26, 26)])
        self.assertEqual(src.resolved, 1)

    def test_no_scope_or_failed_resolve_keeps_the_whole_display(self):
        src = self._source(lambda scope: None)
        self.assertEqual(src._resolve([(0, 0, 1000, 800)]), [(0, 0, 1000, 800)])      # no scope
        src.bus.scope((0, 0, 400, 400))
        self.assertEqual(src._resolve([(0, 0, 1000, 800)]), [(0, 0, 1000, 800)])      # resolver said None

        def boom(scope):
            raise RuntimeError("capture failed")
        src.resolve_full = boom
        self.assertEqual(src._resolve([(0, 0, 1000, 800)]), [(0, 0, 1000, 800)])

    def test_ordinary_rects_are_untouched(self):
        src = self._source(lambda scope: [])
        src.bus.scope((0, 0, 400, 400))
        self.assertEqual(src._resolve([(1, 1, 50, 50)]), [(1, 1, 50, 50)])


class OverrideScopeTests(unittest.TestCase):
    DISPLAY = (3440, -255, 4520, 1665)

    def test_mouse_only_counts_on_the_agent_display(self):
        from os_events import mouse_counts
        self.assertFalse(mouse_counts((1000, 500), self.DISPLAY))      # user on monitor 1
        self.assertTrue(mouse_counts((3500, 0), self.DISPLAY))         # user touches monitor 2
        self.assertTrue(mouse_counts((1000, 500), None))               # unscoped: anywhere halts

    def test_keyboard_counts_by_focused_window(self):
        from os_events import keyboard_counts
        self.assertFalse(keyboard_counts((0, 0, 1200, 900), self.DISPLAY))
        self.assertTrue(keyboard_counts((3560, 45, 3980, 685), self.DISPLAY))
        self.assertTrue(keyboard_counts(None, self.DISPLAY))           # unknown focus: fail-closed
        self.assertTrue(keyboard_counts((0, 0, 10, 10), None))

    def test_scoping_defaults(self):
        from os_events import OsEvents
        self.assertTrue(OsEvents(dirty=False, winevents=False, overrides=False, monitor=1).scope_overrides)
        self.assertFalse(OsEvents(dirty=False, winevents=False, overrides=False).scope_overrides)


class OwnPenTests(unittest.TestCase):
    def test_pen_events_are_ours_only_during_our_stroke(self):
        from os_events import OWN_PEN_STROKE, own_pen_event
        self.assertFalse(own_pen_event(0xFF515780))
        OWN_PEN_STROKE.set()
        try:
            self.assertTrue(own_pen_event(0xFF515780))
            self.assertFalse(own_pen_event(0))              # a real mouse during the stroke
        finally:
            OWN_PEN_STROKE.clear()
