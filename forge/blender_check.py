"""Use a private Win32 desktop; never send user input to an existing Blender window."""
import ctypes
from itertools import product
import json
import os
from pathlib import Path
import re
import subprocess
import time

from PIL import Image

from app_checks import Holo, OUT, RESULTS, decide, report


def rotation(raw):
    """Accept exactly one complete rotation, never infer missing keys from the task."""
    try:
        pairs = json.loads(raw,object_pairs_hook=list)
    except ValueError:
        return None
    if not (isinstance(pairs,list) and len(pairs)==1 and isinstance(pairs[0],tuple)
            and pairs[0][0]=="keys" and isinstance(pairs[0][1],str)):
        return None
    match = re.fullmatch(r"R[ ,+]*([XYZ])[ ,+]*([0-9](?:[ ,+]*[0-9]){0,2})[ ,+]*(?:ENTER|RET|RETURN)",
                         pairs[0][1].strip().upper())
    if match:
        return "R"+match[1]+re.sub(r"[^0-9]","",match[2])
    return None


def transform_grammar(tokenizer):
    """Allow every fixture transform, axis and one-to-three digit magnitude, or cancellation."""
    trie = {}
    for shortcut,axis in product("GRS","XYZ"):
        strings = ['{"keys":"%s %s %d %s"}'%(shortcut,axis,n,end)
                   for n in range(1000) for end in ("Enter","Esc")]
        for ids in tokenizer(strings,add_special_tokens=False,return_attention_mask=False)["input_ids"]:
            node = trie
            for token in ids:
                node = node.setdefault(token,{})
            node[tokenizer.eos_token_id] = {}

    def allowed(prefix):
        node = trie
        for token in prefix:
            node = node[token]
        return list(node)
    return allowed


def propose_rotation(policy,screen,folder):
    prompt = ("Blender Object Mode. Available transforms: "
              "G = move, R = rotate, S = scale. Axes: X, Y, Z. "
              "Task: rotate the selected cube 45 degrees around the global Z axis. "
              "Output one keyboard command "
              "as JSON: {\"keys\":\"<shortcut> <axis> <number> Enter\"}. "
              "Use only literal single-letter keys and digits. No explanation.")
    for name in ("proposal","format-retry"):
        grammar = transform_grammar(policy.proc.tokenizer) if name=="format-retry" else None
        raw = decide(policy,screen,prompt,limit=64,grammar=grammar)
        (folder/(name+".txt")).write_text(raw,encoding="utf8")
        command = rotation(raw)
        if command:
            return command
        prompt += (" Invalid format. Return exactly one JSON field named keys. "
                   "Put the shortcut, axis, digits and Enter or Esc in that one string.")
    return "ESC"


def run(folder, *, pointer=None):
    user = ctypes.WinDLL("user32", use_last_error=True)
    user.CreateDesktopW.restype = ctypes.c_void_p
    user.CloseDesktop.argtypes = [ctypes.c_void_p]
    desk = "NyxBlender"+str(os.getpid())
    handle = user.CreateDesktopW(desk, None, None, 0, 0x01FF, None)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    startup = subprocess.STARTUPINFO()
    startup.lpDesktop = desk
    blender = Path(os.environ["ProgramFiles"]) / "Blender Foundation/Blender 5.2/blender.exe"
    script = Path(__file__).with_name("blender_fixture.py")
    try:
        private = folder / "temp"
        private.mkdir()
        if pointer:
            (folder/"pointer.enabled").touch()
        with (folder/"blender.log").open("xb") as log:
            proc = subprocess.Popen([blender, "--factory-startup","--offline-mode","--disable-autoexec",
                                     "--enable-event-simulate", "-p","0","0","1280","736",
                                     "--python",script,"--",folder], cwd=folder, startupinfo=startup,
                                    env={**os.environ,"BLENDER_USER_RESOURCES":str(folder/"user"),
                                         "TEMP":str(private), "TMP":str(private), "TMPDIR":str(private)},
                                    stdout=log, stderr=subprocess.STDOUT)
            command = None
            proposed = False
            deadline = time.monotonic()+265
            while proc.poll() is None and time.monotonic()<deadline:
                if pointer and (folder/"before.json").exists() and not proposed:
                    with Image.open(folder/"before.png") as im:
                        position = pointer.propose(im.convert("RGB"),"gray cube in the 3D viewport")
                    temp = folder/"selection.part"
                    temp.write_text(json.dumps(position["pixel"]))
                    temp.replace(folder/"selection.json")
                    proposed = True
                source = "selected" if pointer else "before"
                if (folder/(source+".json")).exists() and command is None:
                    screen = Image.open(folder/(source+".png")).convert("RGB").resize((1024,576))
                    policy = pointer.net.model if pointer else Holo(RESULTS/"holo_processor")
                    command = propose_rotation(policy,screen,folder)
                    events = ["ESC"] if command=="ESC" else [
                        command[0],command[1],
                        *["ZERO ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE".split()[int(k)]
                          for k in command[2:]],"RET"]
                    tmp = folder/"command.part"
                    tmp.write_text(json.dumps(events))
                    tmp.replace(folder/"command.json")
                time.sleep(.5)
            if (folder/"outcome.json").exists():
                return dict(json.loads((folder/"outcome.json").read_bytes()), keys=command,
                            action_legend=True,format_retry=(folder/"format-retry.txt").exists())
            return dict(status="error", error="No Blender result", exit=proc.poll())
    finally:
        user.CloseDesktop(handle)


if __name__ == "__main__":
    path = OUT / ("blender-"+str(time.time_ns()))
    path.mkdir()
    report("blender", status="testing", folder=path.name)
    try:
        outcome = run(path)
    except Exception as exc:
        report("blender", status="error", folder=path.name, error=type(exc).__name__)
        raise
    report("blender", folder=path.name, **outcome)
