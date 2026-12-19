"""Launcher kept at the top level for the bar and MCP clients: the code is nyx/v2_stream.py."""
import runpy
import sys
from pathlib import Path

_APP = str(Path(__file__).resolve().parent / "nyx")
if _APP not in sys.path:
    sys.path.insert(0, _APP)
if __name__ == "__main__":
    runpy.run_path(str(Path(_APP) / "v2_stream.py"), run_name="__main__")
else:                                   # imported by name: hand over the real module
    import importlib
    del sys.modules[__name__]
    sys.modules[__name__] = importlib.import_module(__name__)
