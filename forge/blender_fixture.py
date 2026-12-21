"""Runs only in the isolated Blender instance. Observe, inject UI events, verify scene."""
import json
import math
from pathlib import Path
import sys
import time

import bpy
from bpy_extras import view3d_utils


folder = Path(sys.argv[sys.argv.index("--")+1])
start = time.monotonic()
sequence = []
phase = "start"
use_pointer = (folder/"pointer.enabled").exists()
digits = "ZERO ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE".split()
bpy.context.preferences.view.show_splash = False
bpy.context.preferences.filepaths.use_auto_save_temporary_files = False
bpy.context.preferences.filepaths.temporary_directory = str(folder / "temp")


def record(name, data):
    tmp = folder / (name+".part")
    tmp.write_text(json.dumps(data), encoding="utf8")
    tmp.replace(folder / (name+".json"))


def snapshot(name):
    bpy.ops.screen.screenshot(filepath=str(folder / (name+".png")))
    cube = bpy.data.objects.get("Cube")
    return dict(objects=sorted(bpy.data.objects.keys()), rotation=list(cube.rotation_euler)
                if cube else None, mode=bpy.context.mode)


def tick():
    global phase
    if time.monotonic()-start > 240:
        record("outcome", dict(status="timeout"))
        bpy.ops.wm.quit_blender()
        return None
    try:
        win = bpy.context.window_manager.windows[0]
        area = next(a for a in win.screen.areas if a.type == "VIEW_3D")
        coords = dict(x=area.x+area.width//2, y=area.y+area.height//2)
        if phase == "start":
            if use_pointer:
                for obj in bpy.context.selected_objects:
                    obj.select_set(False)
            win.event_simulate(type="MOUSEMOVE", value="NOTHING", **coords)
            phase = "before"
            return .8
        if phase == "before":
            record("before", snapshot("before"))
            phase = "select" if use_pointer else "wait"
        elif phase == "select":
            if not (folder/"selection.json").exists():
                return .2
            point = json.loads((folder/"selection.json").read_bytes())
            if not point or bpy.context.selected_objects or len(bpy.context.window_manager.windows)!=1:
                raise ValueError("Missing point or changed scene")
            x,y = point[0],win.height-1-point[1]
            region = next(r for r in area.regions if r.type=="WINDOW")
            if not (region.x<=x<region.x+region.width and region.y<=y<region.y+region.height):
                raise ValueError("Outside private viewport")
            # Veto only: the geometry check cannot replace the proposed pixel.
            args = region,area.spaces.active.region_3d,(x-region.x,y-region.y)
            origin = view3d_utils.region_2d_to_origin_3d(*args)
            direction = view3d_utils.region_2d_to_vector_3d(*args)
            hit = bpy.context.scene.ray_cast(bpy.context.evaluated_depsgraph_get(),origin,direction)
            if not hit[0] or hit[4].name!="Cube":
                raise ValueError("Pointer missed cube")
            win.event_simulate(type="MOUSEMOVE",value="NOTHING",x=x,y=y)
            for value in ("PRESS","RELEASE"):
                win.event_simulate(type="LEFTMOUSE",value=value,x=x,y=y)
            phase = "verify_selection"
            return .6
        elif phase == "verify_selection":
            if [obj.name for obj in bpy.context.selected_objects]!=["Cube"]:
                raise ValueError("Cube selection not confirmed")
            record("selected",snapshot("selected"))
            phase = "wait"
        elif phase == "wait":
            if not (folder/"command.json").exists():
                return .3
            cmd = json.loads((folder/"command.json").read_bytes())
            if not cmd or any(k not in [*digits, "R","X","Y","Z","RET","ESC"] for k in cmd) or len(cmd)>7:
                raise ValueError("Unpermitted UI action")
            sequence.extend(cmd)
            phase = "run"
        elif phase == "run":
            key = sequence.pop(0)
            for value in ("PRESS", "RELEASE"):
                extra = {"unicode":str(digits.index(key))} if key in digits and value=="PRESS" else {}
                win.event_simulate(type=key, value=value, **extra, **coords)
            if not sequence:
                phase = "after"
                return 1.0
        elif phase == "after":
            actual = snapshot("after")
            before = json.loads((folder/"before.json").read_bytes())
            ok = (actual["objects"] == before["objects"] and actual["mode"] == "OBJECT"
                  and max(map(abs,before["rotation"])) < 1e-5 and
                  all(abs(a-b)<1e-4 for a,b in zip(actual["rotation"], [0,0,math.pi/4])))
            record("outcome", dict(status="passed" if ok else "failed", scene=actual))
            bpy.ops.wm.quit_blender()
            return None
        return .2
    except Exception as exc:
        record("outcome", dict(status="error", error=str(exc)[:200]))
        bpy.ops.wm.quit_blender()
        return None


bpy.app.timers.register(tick, first_interval=3.0)
