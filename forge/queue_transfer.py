"""Run on Colab. Follow a successful motion pilot with a bounded robustness pass."""
import json
from pathlib import Path
import subprocess
import sys
import time


root = Path("/content")


def follow(identity=False):
    pilot = root / ("nyx_forge_02" if identity else "nyx_forge_01")
    second = root / ("nyx_forge_03" if identity else "nyx_forge_02")
    if second.exists():
        raise FileExistsError(second)
    while True:
        last = json.loads((pilot / "history.json").read_bytes())[-1]
        if (pilot / "STOP").exists() or last["status"] in ("failed", "stopped"):
            print("Pilot stopped. Not advancing.")
            return
        if time.time() > last["deadline"] + 90 or time.time() - last["ts"] > 180:
            raise TimeoutError("Pilot did not report a timely completion")
        if last["status"] in ("finished", "plateau"):
            break
        time.sleep(12)
    # Evaluate the actual signal before spending more compute.
    if last["best"] < (.94 if identity else .8) or not (pilot / "best.pt").is_file():
        raise RuntimeError("Pilot failed its validation gate")
    if identity and time.time() - last["start"] > 5600:
        raise TimeoutError("Transfer window expired")
    second.mkdir()
    seconds = 9000 if identity else 5400
    script = "nyx_motor_03.py" if identity else "nyx_motor_02.py"
    with (second / "train.log").open("xb") as log:
        subprocess.run(["timeout", "--kill-after=20s", f"{seconds + 100}s", sys.executable, "-u",
                        str(root / script), "--out", str(second), "--seconds", str(seconds),
                        "--steps", "65000" if identity else "36000", "--transfer", str(pilot / "best.pt"),
                        *(["--identity"] if identity else [])],
                       stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    follow("--identity" in sys.argv)
