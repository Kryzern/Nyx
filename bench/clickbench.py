"""Local visual targeting benchmark. Real window, real capture, no API or physical input."""
import sys as _sys, pathlib as _pl  # code lives in nyx/, benchmarks in bench/, tests in tests/
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1] / _d) for _d in ("nyx", "bench", "tests") if str(_pl.Path(__file__).resolve().parents[1] / _d) not in _sys.path]
import argparse
import ctypes
import math
import random
import statistics
import time

import win32api as api
import win32con as vk
import win32gui as gui

from desktop import Desktop, activate


def trials(seed, count, width, height):
    rng = random.Random(seed)
    for trial in range(count):
        x, y = rng.randrange(95, width-95), rng.randrange(95, height-95)
        radius = rng.choice([2, 3, 4, 6, 8])
        rgb = tuple(rng.randrange(130, 256) for _ in range(3))
        noise = (rng.randint(-12, 12), rng.randint(-12, 12))
        # Similar colors and equal-sized targets on either side of the real one.
        boxes = [(x, y, radius, rgb)]
        gap = 22 if trial % 2 == 0 else rng.randint(30, 49)
        for dx, dy in ((-gap, 0), (gap, 0), (0, gap), (0, -gap)):
            decoy = list(rgb)
            decoy[rng.randrange(3)] -= rng.randint(25, 70)
            boxes.append((x+dx, y+dy, radius, decoy))
        for _ in range(50):
            a, b = rng.randrange(width), rng.randrange(height)
            if math.dist((x, y), (a, b)) > 60:
                boxes.append((a, b, rng.randrange(2, 10), rgb))
        yield boxes, noise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=941)
    parser.add_argument("--count", type=int, default=100)
    args = parser.parse_args()
    desk = Desktop(True)
    m = desk.monitor
    width, height = min(m["width"]-100, 1500), min(m["height"]-100, 850)
    old = gui.GetForegroundWindow()
    receipts = []

    def proc(hwnd, msg, wp, lp):
        if msg == vk.WM_LBUTTONUP:
            receipts.append((lp & 65535, lp >> 16 & 65535))
        return gui.DefWindowProc(hwnd, msg, wp, lp)

    cls = gui.WNDCLASS()
    cls.lpszClassName = "SlipstreamClickBench"
    cls.hInstance = api.GetModuleHandle(None)
    cls.lpfnWndProc = proc
    gui.RegisterClass(cls)
    hwnd = gui.CreateWindow(cls.lpszClassName, "Slipstream Click Benchmark", vk.WS_POPUP | vk.WS_VISIBLE,
                            (m["width"]-width)//2, (m["height"]-height)//2, width, height,
                            0, 0, cls.hInstance, None)
    dc = gui.GetDC(hwnd)
    try:
        activate(hwnd)
        desk.focused = hwnd
        gui.PumpWaitingMessages()
        for method in ("raw", "snap", "approx", "color"):
            hints = random.Random(args.seed + 1)
            times, errors = [], []
            hits = rejected = 0
            started = time.perf_counter()
            for boxes, noise in trials(args.seed, args.count, width, height):
                if gui.GetForegroundWindow() != hwnd or api.GetAsyncKeyState(vk.VK_F12) & 0x8000:
                    raise SystemExit("Stopped: benchmark lost focus or F12 pressed")
                gui.FillRect(dc, (0, 0, width, height), gui.GetStockObject(vk.BLACK_BRUSH))
                for a, b, r, fill in boxes:
                    brush = gui.CreateSolidBrush(api.RGB(*fill))
                    gui.FillRect(dc, (a-r, b-r, a+r+1, b+r+1), brush)
                    gui.DeleteObject(brush)
                ctypes.windll.gdi32.GdiFlush()
                ctypes.windll.dwmapi.DwmFlush()
                x, y, radius, rgb = boxes[0]
                sx, sy = gui.ClientToScreen(hwnd, (x+noise[0], y+noise[1]))
                nx, ny = round(sx*1000/(m["width"]-1)), round(sy*1000/(m["height"]-1))
                command = f"{'click' if method == 'raw' else 'snap'} {nx} {ny}"
                if method == "approx":
                    shifted = bytes(min(255, c + hints.randint(-14, 14)) for c in rgb)
                    command += " #" + shifted.hex()
                elif method == "color":
                    command += " #" + bytes(rgb).hex()
                receipts.clear()
                t0 = time.perf_counter()
                result = desk.run([command])
                gui.PumpWaitingMessages()
                if "error" in result:
                    if not result["error"].startswith("No unambiguous"):
                        raise RuntimeError(result["error"])
                    rejected += 1
                    continue
                if len(receipts) != 1:
                    raise RuntimeError(f"Unexpected click receipts: {receipts}")
                times.append(1000*(time.perf_counter()-t0))
                u, v = receipts[0]
                hits += max(abs(u-x), abs(v-y)) <= radius
                errors.append(math.dist((u, v), (x, y)))
            elapsed = time.perf_counter() - started
            print(f"{method} seed={args.seed}: {hits}/{args.count} hits, {rejected} rejected, "
                  f"{errors.count(0)} exact centers, {hits/elapsed:.1f} hits/s including redraw", flush=True)
            if times:
                print(f"  command to receipt: p50={statistics.median(times):.2f} ms "
                      f"p95={sorted(times)[int(.95*len(times))]:.2f} ms, max error={max(errors):.1f}px")
    finally:
        gui.ReleaseDC(hwnd, dc)
        if gui.IsWindow(hwnd):
            restore = gui.GetForegroundWindow() == hwnd
            gui.DestroyWindow(hwnd)
            if restore and old and gui.IsWindow(old):
                activate(old)


if __name__ == "__main__":
    main()
