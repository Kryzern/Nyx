"""Tests for v2_executor. Real SceneBus, fake clock, fake dispatch.

No desktop, no API, no injected OS input: the "screen change" is a
feed_dirty call made from inside the fake dispatch, exactly as the DXGI
source would from its own thread.
"""
import sys as _sys, pathlib as _pl  # code lives in nyx/, benchmarks in bench/, tests in tests/
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1] / _d) for _d in ("nyx", "bench", "tests") if str(_pl.Path(__file__).resolve().parents[1] / _d) not in _sys.path]
import asyncio
import threading
import time
import unittest

from os_events import SceneBus, Stamp
from v2_executor import OWN_POPUP_CLASSES, Executor, Step, window_is_own_ui

REGION = (100, 100, 200, 200)
INSIDE = (120, 120, 140, 140)
ELSEWHERE = (500, 500, 560, 560)


class FakeClock:
    """Monotonic clock with a fixed base that still tracks real elapsed time,
    so SceneBus deadlines and condition waits expire in real time."""

    def __init__(self, start=1_000_000_000):
        self._base = start
        self._real0 = time.perf_counter_ns()
        self._offset = 0
        self.lock = threading.Lock()

    def __call__(self):
        with self.lock:
            return self._base + self._offset + (time.perf_counter_ns() - self._real0)

    def advance(self, ns):
        with self.lock:
            self._offset += ns


def make(bus=None):
    clock = FakeClock()
    bus = bus or SceneBus(clock=clock)
    return Executor(bus), bus, clock


def step(bus, fn, **kw):
    kw.setdefault("stamp", bus.stamp())
    kw.setdefault("expected_region", REGION)
    kw.setdefault("evidence_timeout_ms", 2000)
    return Step("s", fn, **kw)


def evidence_after(bus, rect=INSIDE, clock=None, delay_s=0.05):
    """Fake dispatch: do the action, then the expected region changes."""
    def fn():
        if clock is not None:
            clock.advance(1_000_000)
        # The executor opens its evidence window when the input lands, so
        # change follows the action; small delay stands in for the OS round trip.
        timer = threading.Timer(delay_s, lambda: bus.feed_dirty([rect]))
        timer.start()
        return "dispatched"
    return fn


class ExecuteTests(unittest.TestCase):
    def test_advances_on_evidence_inside_expected_region(self):
        ex, bus, clock = make()
        result = ex.execute(step(bus, evidence_after(bus, clock=clock)))
        self.assertEqual((result.status, result.reason), ("advanced", "ok"))
        self.assertEqual(result.value, "dispatched")

    def test_change_outside_region_is_not_evidence(self):
        ex, bus, clock = make()
        s = step(bus, evidence_after(bus, ELSEWHERE, clock), evidence_timeout_ms=60)
        result = ex.execute(s)
        self.assertEqual((result.status, result.reason), ("no_evidence", "timeout"))

    def test_no_expected_region_never_advances(self):
        ex, bus, clock = make()
        s = step(bus, evidence_after(bus, clock=clock), expected_region=None)
        result = ex.execute(s)
        self.assertEqual((result.status, result.reason),
                         ("no_evidence", "no_expected_region"))
        self.assertEqual(result.value, "dispatched")  # dispatched, not confirmed

    def test_quiet_timeout_is_observe_not_success(self):
        ex, bus, clock = make()
        s = step(bus, lambda: None, evidence_timeout_ms=60)
        self.assertEqual(ex.execute(s).status, "no_evidence")

    def test_stale_scene_stamp_refused_before_dispatch(self):
        ex, bus, clock = make()
        s = step(bus, evidence_after(bus, clock=clock))
        bus.feed_window(42)  # device surprise bumps the scene generation
        self.assertEqual((ex.execute(s).status, ex.execute(s).reason),
                         ("refused", "scene"))

    def test_stale_intent_stamp_refused_before_dispatch(self):
        ex, bus, clock = make()
        s = step(bus, evidence_after(bus, clock=clock))
        bus.feed_override("mouse")
        result = ex.execute(s)
        self.assertEqual((result.status, result.reason), ("refused", "intent"))

    def test_halt_between_plan_and_dispatch_refuses(self):
        ex, bus, clock = make()
        s = step(bus, evidence_after(bus, clock=clock))
        ex.halt("speech onset")
        self.assertEqual((ex.execute(s).status, ex.execute(s).reason),
                         ("refused", "intent"))

    def test_halt_while_waiting_for_evidence_ends_halted(self):
        ex, bus, clock = make()

        def action():
            threading.Timer(0.05, lambda: ex.halt("typed correction")).start()
            threading.Timer(0.12, lambda: bus.feed_dirty([INSIDE])).start()

        result = ex.execute(step(bus, action))
        self.assertEqual((result.status, result.reason), ("halted", "intent"))

    def test_scene_change_after_evidence_does_not_negate_landed_click(self):
        # review #210 live case: in-region evidence lands at ~7 ms, the
        # click's real consequence (result display outside the region)
        # paints at ~13 ms and bumps the scene. The full-stamp recheck
        # reported correct clicks as halted. Post-evidence recheck must be
        # intent-only: scene consequences after dispatch are normal.
        ex, bus, clock = make()

        def action():
            bus.feed_dirty([INSIDE])       # evidence inside expected_region
            bus.feed_dirty([ELSEWHERE])    # consequence outside it: scene bump
            return "dispatched"

        result = ex.execute(step(bus, action))
        self.assertEqual((result.status, result.reason), ("advanced", "ok"))
        self.assertGreater(bus.ids[0], result.stamp.scene_id)  # scene did bump

    def test_scene_bump_after_evidence_still_freezes_next_step(self):
        # Intent-only post-evidence recheck must not unfreeze the queue:
        # a following step carrying the old stamp refuses on the full
        # pre-dispatch check.
        ex, bus, clock = make()
        ran = []

        def action():
            bus.feed_dirty([INSIDE])
            bus.feed_dirty([ELSEWHERE])
            return "dispatched"

        s1 = step(bus, action)
        s2 = step(bus, lambda: ran.append(2))  # same stamp as s1
        results = ex.run_queue([s1, s2])
        self.assertEqual([r.status for r in results], ["advanced", "refused"])
        self.assertEqual(results[1].reason, "scene")
        self.assertEqual(ran, [])

    def test_ambiguous_target_refused_even_with_passing_target_ok(self):
        ex, bus, clock = make()
        s = step(bus, evidence_after(bus, clock=clock),
                 ambiguous=True, target_ok=lambda: True)
        result = ex.execute(s)
        self.assertEqual((result.status, result.reason), ("refused", "ambiguous"))

    def test_failing_target_check_refuses(self):
        ex, bus, clock = make()
        s = step(bus, evidence_after(bus, clock=clock), target_ok=lambda: False)
        self.assertEqual((ex.execute(s).status, ex.execute(s).reason),
                         ("refused", "target"))

    def test_target_check_exception_refuses_fail_closed(self):
        ex, bus, clock = make()

        def boom():
            raise RuntimeError("uia unavailable")

        s = step(bus, evidence_after(bus, clock=clock), target_ok=boom)
        self.assertEqual((ex.execute(s).status, ex.execute(s).reason),
                         ("refused", "target_error"))

    def test_predicted_region_cleared_after_every_outcome(self):
        # A leftover expected region would keep suppressing scene bumps for
        # changes outside it after the step ended (deepseek review item).
        ex, bus, clock = make()
        scene_before = bus.ids[0]
        ex.execute(step(bus, evidence_after(bus, clock=clock)))
        bus.feed_dirty([ELSEWHERE])  # outside any region: must bump the scene
        self.assertEqual(bus.ids[0], scene_before + 1)

        ex2, bus2, clock2 = make()
        no_change = step(bus2, lambda: None, evidence_timeout_ms=40)
        ex2.execute(no_change)
        scene2 = bus2.ids[0]
        bus2.feed_dirty([ELSEWHERE])
        self.assertEqual(bus2.ids[0], scene2 + 1)

    def test_dispatch_exception_is_error_not_refusal(self):
        ex, bus, clock = make()

        def bad():
            raise OSError("device gone")

        result = ex.execute(step(bus, bad))
        self.assertEqual(result.status, "error")
        self.assertTrue(result.reason.startswith("error:"))
        bus.feed_dirty([ELSEWHERE])  # region cleared on the error path too
        self.assertGreater(bus.ids[0], result.stamp.scene_id)

    def test_unstamped_step_stamps_at_execution_time(self):
        ex, bus, clock = make()
        s = Step("s", evidence_after(bus, clock=clock), expected_region=REGION,
                 evidence_timeout_ms=2000)
        self.assertEqual(ex.execute(s).status, "advanced")

    def test_hover_after_dispatch_without_approach_advances_wrongly(self):
        # Documented hazard (review #122): with no approach, a hover-only
        # repaint after dispatch counts as evidence. This is why pointer
        # steps should pass `approach`; the next test is the fix.
        ex, bus, clock = make()

        def hover_only():
            t = threading.Timer(0.03, lambda: bus.feed_dirty([INSIDE]))
            t.daemon = True
            t.start()

        result = ex.execute(step(bus, hover_only))
        self.assertEqual(result.status, "advanced")

    def test_hover_only_with_approach_is_no_evidence(self):
        # The failing case (#122): the pointer move is the approach, the
        # click does nothing, and only the hover repaint lands in the
        # region. The approach settle must consume it, so the step ends
        # no_evidence, never advanced.
        ex, bus, clock = make()

        def approach():
            bus.feed_dirty([INSIDE])  # hover highlight paints synchronously

        def click_noop():
            return "clicked"

        s = step(bus, click_noop, approach=approach,
                 approach_settle_ms=80, approach_ceiling_ms=400)
        result = ex.execute(s)
        self.assertEqual((result.status, result.reason), ("no_evidence", "timeout"))
        self.assertEqual(result.value, "clicked")

    def test_approach_zone_hover_glow_does_not_refuse(self):
        # review #186 live case: the pointer move makes a Fluent reveal glow
        # repaint the 3x2 NEIGHBOURHOOD of buttons, outside the small strict
        # expected region. With approach those repaints happen during the
        # approach, so they must not bump the scene and refuse the click.
        ex, bus, clock = make()
        glow = [(60, 60, 90, 90), (220, 100, 250, 130), (100, 220, 130, 250)]
        zone = (0, 0, 300, 300)
        expected = (100, 100, 200, 200)

        def approach():
            bus.feed_dirty(glow)  # neighbours repaint; stays inside the zone

        s = step(bus, evidence_after(bus, clock=clock), approach=approach,
                 expected_region=expected, approach_region=zone,
                 approach_settle_ms=80, approach_ceiling_ms=400)
        result = ex.execute(s)
        self.assertEqual((result.status, result.reason), ("advanced", "ok"))

    def test_approach_zone_default_inflation_covers_neighbours(self):
        # No explicit approach_region: the zone defaults to expected inflated
        # by one target width, enough for the one-button reveal glow.
        ex, bus, clock = make()
        glow = [(205, 100, 235, 130)]  # just right of REGION's right edge

        def approach():
            bus.feed_dirty(glow)

        s = step(bus, evidence_after(bus, clock=clock), approach=approach,
                 approach_settle_ms=80, approach_ceiling_ms=400)
        result = ex.execute(s)
        self.assertEqual((result.status, result.reason), ("advanced", "ok"))

    def test_approach_zone_still_refuses_real_surprise(self):
        # The zone excuses dirty rects only. A new window during approach
        # still bumps the scene and the click is refused.
        ex, bus, clock = make()
        ran = []

        def approach():
            bus.feed_window(99)

        s = step(bus, lambda: ran.append(1), approach=approach,
                 approach_region=(0, 0, 300, 300))
        result = ex.execute(s)
        self.assertEqual((result.status, result.reason), ("refused", "scene"))
        self.assertEqual(ran, [])

    def test_approach_zone_narrows_back_before_click(self):
        # After approach the executor must expect the STRICT region again:
        # post-click paint inside the zone but outside expected_region is a
        # surprise (scene bump), never evidence to advance.
        ex, bus, clock = make()
        zone_only = (220, 220, 250, 250)  # inside zone, outside REGION

        def approach():
            pass

        def click_paints_zone_only():
            bus.feed_dirty([zone_only])
            return "clicked"

        s = step(bus, click_paints_zone_only, approach=approach,
                 approach_region=(0, 0, 300, 300),
                 approach_settle_ms=60, approach_ceiling_ms=300,
                 evidence_timeout_ms=120)
        result = ex.execute(s)
        self.assertEqual((result.status, result.reason), ("no_evidence", "timeout"))
        self.assertGreater(bus.ids[0], result.stamp.scene_id)  # it bumped scene

    def test_approach_then_real_evidence_still_advances(self):
        ex, bus, clock = make()

        def approach():
            bus.feed_dirty([INSIDE])  # hover paint, must not count

        s = step(bus, evidence_after(bus, clock=clock), approach=approach,
                 approach_settle_ms=80, approach_ceiling_ms=400)
        result = ex.execute(s)
        self.assertEqual((result.status, result.reason), ("advanced", "ok"))

    def test_approach_halts_before_action(self):
        # A halt during the approach settle must refuse before the click:
        # approach runs, stamp bumps, action never dispatches.
        ex, bus, clock = make()
        ran = []

        def approach():
            ex.halt("speech onset")

        s = step(bus, lambda: ran.append(1), approach=approach)
        result = ex.execute(s)
        self.assertEqual((result.status, result.reason), ("refused", "intent"))
        self.assertEqual(ran, [])

    def test_evidence_painted_during_action_counts(self):
        # review #89 race: a fast paint lands while action() is still running.
        # The window opens just before dispatch, so this must advance, not
        # time out waiting for a second paint that will never come.
        ex, bus, clock = make()

        def paints_immediately():
            bus.feed_dirty([INSIDE])
            return "dispatched"

        result = ex.execute(step(bus, paints_immediately))
        self.assertEqual((result.status, result.reason), ("advanced", "ok"))

    def test_oversized_dirty_rect_is_not_evidence(self):
        # review #158 live result: DXGI whole-display rects must not pass as
        # evidence for a small region. Bus caps this; executor must time out.
        ex, bus, clock = make()

        def paints_everything():
            bus.feed_dirty([(0, 0, 3440, 1440)])
            return "dispatched"

        s = step(bus, paints_everything, evidence_timeout_ms=120)
        result = ex.execute(s)
        self.assertEqual((result.status, result.reason), ("no_evidence", "timeout"))

    def test_require_capture_refuses_without_capture(self):
        ex, bus, clock = make()
        s = step(bus, evidence_after(bus, clock=clock), require_capture=True)
        self.assertEqual((ex.execute(s).status, ex.execute(s).reason),
                         ("refused", "no_capture"))
        bus.set_capturing(True)
        # The stamp predates capture but generations match; capture was off only.
        self.assertEqual(ex.execute(s).status, "advanced")

    def test_hover_region_settles_fast_while_expected_region_busy(self):
        # Hover box is quiet, consequence region keeps animating. Settle must
        # use hover_region, so the click proceeds without the 400 ms ceiling
        # and without reading the busy animation as its own evidence.
        ex, bus, clock = make()
        hover = (120, 120, 140, 140)
        busy = (150, 150, 180, 180)
        stop = threading.Event()

        def noise():
            while not stop.is_set():
                bus.feed_dirty([busy])
                time.sleep(0.005)

        t = threading.Thread(target=noise, daemon=True)
        t.start()
        try:
            def approach():
                bus.feed_dirty([hover])

            def click():
                stop.set()
                timer = threading.Timer(0.02, lambda: bus.feed_dirty([hover]))
                timer.daemon = True
                timer.start()
                return "clicked"

            s = step(bus, click, approach=approach, hover_region=hover,
                     approach_settle_ms=60, approach_ceiling_ms=300,
                     evidence_timeout_ms=500)
            start = time.perf_counter()
            result = ex.execute(s)
            elapsed = time.perf_counter() - start
        finally:
            stop.set()
            t.join(timeout=1)
        self.assertEqual((result.status, result.reason), ("advanced", "ok"))
        self.assertLess(elapsed, 0.25)

    def test_queue_second_step_gets_fresh_evidence_window(self):
        # Micro-step batch safety: evidence for step 1 must not advance step 2.
        ex, bus, clock = make()
        ran = []
        s1 = step(bus, evidence_after(bus, clock=clock))
        s2 = step(bus, lambda: ran.append(2), evidence_timeout_ms=80)
        results = ex.run_queue([s1, s2])
        self.assertEqual([r.status for r in results], ["advanced", "no_evidence"])
        self.assertEqual(ran, [2])


class LenientSceneTests(unittest.TestCase):
    """strict_scene=False (Kryzern #293, review #294): a safe, reversible
    click may carry on after dirty-rect repaints outside its region, but a
    user halt, a new top-level window or a lost capture still stops it.
    """

    def _step(self, bus, clock, **kw):
        return step(bus, evidence_after(bus, clock=clock), **kw)

    def test_default_strict_step_still_refuses_outside_repaint(self):
        ex, bus, clock = make()
        s = self._step(bus, clock)
        bus.feed_dirty([ELSEWHERE])  # hover glow / canvas repaint elsewhere
        result = ex.execute(s)
        self.assertEqual((result.status, result.reason), ("refused", "scene"))

    def test_lenient_step_ignores_outside_repaint(self):
        ex, bus, clock = make()
        s = self._step(bus, clock, strict_scene=False)
        bus.feed_dirty([ELSEWHERE])
        result = ex.execute(s)
        self.assertEqual((result.status, result.reason), ("advanced", "ok"))

    def test_lenient_step_still_refuses_new_top_level_window(self):
        ex, bus, clock = make()
        s = self._step(bus, clock, strict_scene=False)
        bus.feed_window(4242)  # a real surprise, not an app repaint
        result = ex.execute(s)
        self.assertEqual((result.status, result.reason), ("refused", "scene"))

    def test_lenient_step_still_refuses_lost_capture(self):
        ex, bus, clock = make()
        s = self._step(bus, clock, strict_scene=False)
        bus.feed_capture_lost()
        result = ex.execute(s)
        self.assertEqual((result.status, result.reason), ("refused", "scene"))

    def test_lenient_step_still_refuses_user_override(self):
        ex, bus, clock = make()
        s = self._step(bus, clock, strict_scene=False)
        bus.feed_override("mouse")
        result = ex.execute(s)
        self.assertEqual((result.status, result.reason), ("refused", "intent"))

    def test_lenient_step_still_refuses_failed_target_check(self):
        ex, bus, clock = make()
        s = self._step(bus, clock, strict_scene=False, target_ok=lambda: False)
        bus.feed_dirty([ELSEWHERE])
        result = ex.execute(s)
        self.assertEqual((result.status, result.reason), ("refused", "target"))

    def test_commit_barrier_excuses_only_pixels(self):
        # A blinking caret must not block Send (live night suite); a window still does.
        ex, bus, clock = make()
        s = self._step(bus, clock, strict_scene=True, commit_barrier=True)
        bus.feed_dirty([ELSEWHERE])
        self.assertEqual(ex.execute(s).status, "advanced")
        ex, bus, clock = make()
        s = self._step(bus, clock, strict_scene=False, commit_barrier=True)
        bus.feed_dirty([ELSEWHERE])
        bus.feed_window(77)
        result = ex.execute(s)
        self.assertEqual((result.status, result.reason), ("refused", "scene"))

    def test_lenient_mixed_log_with_a_window_event_still_refuses(self):
        ex, bus, clock = make()
        s = self._step(bus, clock, strict_scene=False)
        bus.feed_dirty([ELSEWHERE])
        bus.feed_window(77)
        bus.feed_dirty([ELSEWHERE])  # scene keeps drifting afterwards
        result = ex.execute(s)
        self.assertEqual((result.status, result.reason), ("refused", "scene"))

    def test_lenient_step_ignores_outside_repaint_during_approach(self):
        ex, bus, clock = make()

        def approach():
            bus.feed_dirty([ELSEWHERE])  # paints while the pointer moves

        s = self._step(bus, clock, approach=approach, strict_scene=False,
                       approach_settle_ms=60, approach_ceiling_ms=300)
        result = ex.execute(s)
        self.assertEqual((result.status, result.reason), ("advanced", "ok"))

    def test_popup_classes_cover_menus_tooltips_and_winui_flyouts(self):
        for cls in ("#32768", "tooltips_class32", "Xaml_WindowedPopupClass",
                    "PopupHost", "DropDown", "ComboLBox",
                    "Microsoft.UI.Content.PopupWindowSiteBridge"):
            self.assertIn(cls, OWN_POPUP_CLASSES)
        # A dialog is never the app's own menu: it must stay fatal.
        self.assertNotIn("#32770", OWN_POPUP_CLASSES)

    def test_default_classifier_is_the_menu_one(self):
        ex, _, _ = make()
        self.assertIs(ex.window_ok, window_is_own_ui)

    def test_own_menu_popup_is_excused_on_a_lenient_step(self):
        # Kryzern #322: real menus. Opening the target app's own menu is a
        # window event, but it is the app reacting, not a surprise.
        clock = FakeClock()
        bus = SceneBus(clock=clock)
        ex = Executor(bus, window_ok=lambda hwnd, root: hwnd == 4242)
        s = step(bus, evidence_after(bus, clock=clock), strict_scene=False)
        bus.feed_window(4242)
        result = ex.execute(s)
        self.assertEqual((result.status, result.reason), ("advanced", "ok"))

    def test_foreign_menu_popup_still_refuses(self):
        # The same event from a process that is not the target's own.
        clock = FakeClock()
        bus = SceneBus(clock=clock)
        ex = Executor(bus, window_ok=lambda hwnd, root: False)
        s = step(bus, evidence_after(bus, clock=clock), strict_scene=False)
        bus.feed_window(4242)
        result = ex.execute(s)
        self.assertEqual((result.status, result.reason), ("refused", "scene"))

    def test_classifier_fails_closed_without_a_root_or_a_real_window(self):
        self.assertFalse(window_is_own_ui(4242, None))
        self.assertFalse(window_is_own_ui(0, 7))
        self.assertFalse(window_is_own_ui(4242, 7))  # no such window
        self.assertFalse(window_is_own_ui(7, 7))  # root itself is not a popup

    def test_lenient_step_window_during_approach_refuses_before_action(self):
        ex, bus, clock = make()
        clicked = []

        def approach():
            bus.feed_window(99)

        s = step(bus, lambda: clicked.append(1), approach=approach,
                 strict_scene=False, approach_settle_ms=60,
                 approach_ceiling_ms=300)
        result = ex.execute(s)
        self.assertEqual((result.status, result.reason), ("refused", "scene"))
        self.assertEqual(clicked, [])


class VirtualPointerTests(unittest.TestCase):
    """Virtual clicks and synthetic strokes may repaint nothing (Kryzern #252).

    `confirm` is the positive non-pixel proof for that path. It must never
    turn silence or an error into an advance, and a halt still wins.
    """

    def test_virtual_click_confirmed_by_uia_without_any_repaint(self):
        ex, bus, clock = make()
        clicked = []
        posted = {"landed": False}

        def action():
            clicked.append(1)
            posted["landed"] = True  # the app state changed, the screen did not
            return "posted"

        s = step(bus, action, confirm=lambda: posted["landed"], evidence_timeout_ms=400)
        start = time.perf_counter()
        result = ex.execute(s)
        elapsed = time.perf_counter() - start
        self.assertEqual((result.status, result.reason), ("advanced", "ok"))
        self.assertEqual(clicked, [1])
        self.assertEqual(result.value, "posted")
        self.assertLess(elapsed, 0.2)  # polled, not waited out to the timeout

    def test_confirm_false_without_evidence_is_no_evidence(self):
        ex, bus, clock = make()
        s = step(bus, lambda: None, confirm=lambda: False, evidence_timeout_ms=80)
        result = ex.execute(s)
        self.assertEqual((result.status, result.reason), ("no_evidence", "timeout"))

    def test_confirm_exception_is_not_confirmation(self):
        ex, bus, clock = make()

        def broken():
            raise RuntimeError("uia unavailable")

        s = step(bus, lambda: None, confirm=broken, evidence_timeout_ms=80)
        self.assertEqual(ex.execute(s).status, "no_evidence")

    def test_confirm_can_stand_in_for_a_region_for_virtual_clicks(self):
        # A posted click has no hover and may pixel-paint nothing, so there is
        # no region to watch; the state check alone still must prove the click.
        ex, bus, clock = make()
        landed = {"ok": False}

        def action():
            landed["ok"] = True
            return "posted"

        s = step(bus, action, expected_region=None, confirm=lambda: landed["ok"])
        self.assertEqual(ex.execute(s).status, "advanced")

    def test_halt_still_wins_over_a_confirming_check(self):
        ex, bus, clock = make()

        def action():
            ex.halt("physical input on the agent display")
            return "posted"

        s = step(bus, action, confirm=lambda: True)
        result = ex.execute(s)
        self.assertEqual((result.status, result.reason), ("halted", "intent"))

    def test_no_region_and_no_confirm_still_never_advances(self):
        # Unchanged fail-closed default: no region and no check is not proof.
        ex, bus, clock = make()
        s = step(bus, lambda: None, expected_region=None, evidence_timeout_ms=60)
        result = ex.execute(s)
        self.assertEqual((result.status, result.reason),
                         ("no_evidence", "no_expected_region"))


class LiveRunShapeTests(unittest.TestCase):
    """The shape of a real 8-act Calculator run (#236), pinned offline.

    Each act is decide-then-execute with a fresh stamp, as the runtime does.
    A refusal caused by a DXGI whole-display report must never dispatch, and
    it must not poison the next act. An act the app ignored stays
    no_evidence. A user override mid-act is halted, not advanced.
    """

    SHAPE = ["evidence", "coalesced", "evidence", "evidence",
             "evidence", "ignored", "override", "evidence"]
    STATUS = ["advanced", "refused", "advanced", "advanced",
              "advanced", "no_evidence", "halted", "advanced"]

    def test_8_act_run_keeps_the_safety_contract(self):
        ex, bus, clock = make()
        dispatched = []

        def evidence(delay=0.02):
            timer = threading.Timer(delay, lambda: bus.feed_dirty([INSIDE]))
            timer.daemon = True
            timer.start()

        def act(kind):
            def approach():
                # Fluent reveal glow on the neighbouring buttons: inside the
                # approach zone, outside the strict evidence region.
                bus.feed_dirty([(60, 60, 90, 90), (220, 220, 250, 250)])

            def action():
                dispatched.append(kind)
                if kind == "evidence":
                    evidence()
                elif kind == "override":
                    ex.halt("physical input during the model call")
                    evidence(0.01)
                return kind

            step = Step(f"act_{kind}", action, stamp=bus.stamp(),
                        expected_region=REGION, approach=approach,
                        approach_settle_ms=40, approach_ceiling_ms=150,
                        evidence_timeout_ms=120)
            if kind == "coalesced":
                # DXGI reported the whole display before this act dispatched:
                # the stamp is stale, so refuse rather than guess.
                bus.feed_dirty([(0, 0, 3440, 1440)])
            return ex.execute(step)

        results = [act(kind) for kind in self.SHAPE]
        self.assertEqual([r.status for r in results], self.STATUS)
        self.assertEqual([r.reason for r in results if r.status == "refused"], ["scene"])
        self.assertEqual([r.reason for r in results if r.status == "halted"], ["intent"])
        # One dispatch per act that was allowed to dispatch; the refused act
        # never sent input, and every advance had real evidence.
        self.assertEqual(dispatched, [k for k in self.SHAPE if k != "coalesced"])


class QueueTests(unittest.TestCase):
    def test_queue_stops_at_first_non_advance(self):
        ex, bus, clock = make()
        ran = []
        s1 = step(bus, lambda: ran.append(1) or evidence_after(bus, clock=clock)(),
                  root=7)
        s2 = step(bus, lambda: ran.append(2), evidence_timeout_ms=60)  # no change
        s3 = step(bus, lambda: ran.append(3))
        results = ex.run_queue([s1, s2, s3])
        self.assertEqual([r.status for r in results], ["advanced", "no_evidence"])
        self.assertEqual(ran, [1, 2])  # step 3 frozen behind the refusal

    def test_halt_freezes_remaining_queue(self):
        ex, bus, clock = make()
        ran = []
        s1 = step(bus, lambda: (ran.append(1), ex.halt("vad"), evidence_after(bus, clock=clock)())[2])
        s2 = Step("s2", lambda: ran.append(2), expected_region=REGION,
                  evidence_timeout_ms=60)
        results = ex.run_queue([s1, s2])
        # s1 saw evidence then found its intent generation bumped.
        self.assertEqual(results[0].status, "halted")
        self.assertEqual(len(results), 1)
        self.assertEqual(ran, [1])

    def test_async_wrapper_advances(self):
        ex, bus, clock = make()
        s = step(bus, evidence_after(bus, clock=clock))
        result = asyncio.run(ex.aexecute(s))
        self.assertEqual(result.status, "advanced")

    def test_async_queue(self):
        ex, bus, clock = make()
        s1 = step(bus, evidence_after(bus, clock=clock))
        s2 = Step("s2", evidence_after(bus, clock=clock), expected_region=REGION,
                  evidence_timeout_ms=2000)
        results = asyncio.run(ex.arun_queue([s1, s2]))
        self.assertEqual([r.status for r in results], ["advanced", "advanced"])

    def test_run_specs_stamps_a_step_the_builder_left_unstamped(self):
        from types import SimpleNamespace
        ex, bus, clock = make()

        def build(spec):
            return Step("s", evidence_after(bus, clock=clock),
                        expected_region=REGION, evidence_timeout_ms=2000)

        results = ex.run_specs([SimpleNamespace(op="click")], build=build)
        self.assertEqual(results[0].status, "advanced")
        self.assertIsNotNone(results[0].stamp)

    def test_run_specs_uses_the_caller_stamp_and_a_stale_one_refuses(self):
        from types import SimpleNamespace
        ex, bus, clock = make()
        stale = bus.stamp()
        bus.feed_window(9)  # a surprise after the caller stamped
        ran = []

        def build(spec):
            return Step("s", lambda: ran.append(1), expected_region=REGION)

        results = ex.run_specs([SimpleNamespace(op="click")], build=build, stamp=stale)
        self.assertEqual((results[0].status, results[0].reason), ("refused", "scene"))
        self.assertEqual(ran, [])

    def test_run_specs_stops_on_first_non_advance(self):
        # Gemini 2-4 step batch through run_specs: step 2 makes no change,
        # step 3 must never dispatch.
        from types import SimpleNamespace
        ex, bus, clock = make()
        ran = []
        specs = [SimpleNamespace(op="click"), SimpleNamespace(op="click"),
                 SimpleNamespace(op="click")]

        counter = {"n": 0}

        def build(spec):
            counter["n"] += 1
            idx = counter["n"]
            if idx == 1:
                fn = evidence_after(bus, clock=clock)
            elif idx == 2:
                def fn():
                    ran.append(2)
            else:
                def fn():
                    ran.append(3)
            return Step(f"spec{idx}", fn, stamp=bus.stamp(),
                        expected_region=REGION, evidence_timeout_ms=80 if idx > 1 else 2000)

        results = ex.run_specs(specs, build=build)
        self.assertEqual([r.status for r in results], ["advanced", "no_evidence"])
        self.assertEqual(ran, [2])  # step 3 frozen

    def test_run_specs_lenient_batch_survives_a_steps_own_repaint(self):
        # review #299 wiring: build() sets strict_scene=spec.commit_barrier
        # (barriers strict, safe acts lenient). Step 1's own consequence (a
        # paint outside its strict region) bumps the scene; that must not
        # freeze step 2 of the same batch.
        from types import SimpleNamespace
        ex, bus, clock = make()
        ran = []
        specs = [SimpleNamespace(commit_barrier=False),
                 SimpleNamespace(commit_barrier=False)]

        def build(spec):
            if spec is specs[0]:
                def fn():
                    bus.feed_dirty([INSIDE])
                    bus.feed_dirty([ELSEWHERE])  # own consequence: scene bump
                    ran.append(1)
            else:
                def fn():
                    t = threading.Timer(0.01, lambda: bus.feed_dirty([INSIDE]))
                    t.daemon = True
                    t.start()
                    ran.append(2)
            return Step("s", fn, stamp=bus.stamp(), expected_region=REGION,
                        evidence_timeout_ms=2000,
                        strict_scene=spec.commit_barrier)

        results = ex.run_specs(specs, build=build)
        self.assertEqual([r.status for r in results], ["advanced", "advanced"])
        self.assertEqual(ran, [1, 2])

    def test_run_specs_barrier_spec_stays_strict_in_a_lenient_batch(self):
        # The same builder, one barrier spec: it must refuse on the scene
        # bump instead of carrying the loosened gate into Send/Delete.
        from types import SimpleNamespace
        ex, bus, clock = make()
        ran = []
        specs = [SimpleNamespace(commit_barrier=False),
                 SimpleNamespace(commit_barrier=True)]

        def build(spec):
            if spec is specs[0]:
                def fn():
                    bus.feed_dirty([INSIDE])
                    bus.feed_dirty([ELSEWHERE])
                    ran.append(1)
            else:
                def fn():
                    ran.append(2)
            return Step("s", fn, stamp=bus.stamp(), expected_region=REGION,
                        evidence_timeout_ms=2000,
                        strict_scene=spec.commit_barrier)

        results = ex.run_specs(specs, build=build)
        self.assertEqual([r.status for r in results], ["advanced", "refused"])
        self.assertEqual(results[1].reason, "scene")
        self.assertEqual(ran, [1])


if __name__ == "__main__":
    unittest.main()


class PixelFallbackTests(unittest.TestCase):
    def test_pixels_differ(self):
        import numpy as np
        from v2_executor import pixels_differ
        a = np.zeros((100, 100), dtype=np.int16)
        b = a.copy(); b[10:20, 10:60] = 200          # an arrow appeared
        c = a.copy(); c[50, 50:53] = 200              # caret blink
        self.assertTrue(pixels_differ(a, b))
        self.assertFalse(pixels_differ(a, c))
        self.assertFalse(pixels_differ(a, None))


class PixelFallbackTests(unittest.TestCase):
    def test_pixels_differ(self):
        import numpy as np
        from v2_executor import pixels_differ
        a = np.zeros((100, 100), dtype=np.int16)
        b = a.copy(); b[10:20, 10:60] = 200          # an arrow appeared
        c = a.copy(); c[50, 50:53] = 200              # caret blink
        self.assertTrue(pixels_differ(a, b))
        self.assertFalse(pixels_differ(a, c))
        self.assertFalse(pixels_differ(a, None))
