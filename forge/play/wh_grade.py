"""Runs one of WebHarbor's checks on Windows. Some of them fetch the databases with `docker cp`: here that is a plain copy.
python wh_grade.py SITE_COPY MODULE --run_dir DIR"""
import os, pathlib, runpy, shutil, subprocess, sys

here, name = pathlib.Path(sys.argv[1]), sys.argv[2]
real = subprocess.Popen


def place(x):
    x = str(x)
    if ":" in x[2:] and not pathlib.Path(x).exists():
        x = x.split(":", 1)[1]
    parts = x.replace("\\", "/").split("/opt/WebSyn/")
    if len(parts) == 2:
        return str(here/"/".join(parts[1].split("/")[1:]))
    return x


class Popen(real):
    def __init__(self, args, *a, **k):
        if isinstance(args, (list, tuple)) and args and str(args[0]) == "docker":
            args = list(args)
            code = "import sys; sys.exit(1)"
            if args[1] == "cp":
                a_, b_ = place(args[-2]), str(args[-1])
                code = f"import shutil,os; s={a_!r}; d={b_!r}; shutil.copytree(s,d,dirs_exist_ok=True) if os.path.isdir(s) else shutil.copy2(s,d)"
            elif args[1] == "exec":
                rest = [x for x in args[2:] if x not in ("-i", "-t", "-it")][1:]
                rest = [place(x) if "/opt/WebSyn/" in str(x) else x for x in rest]
                if rest and str(rest[0]).startswith("python"):
                    rest[0] = sys.executable
                args = rest
                code = None
            if code:
                args = [sys.executable, "-c", code]
        super().__init__(args, *a, **k)


subprocess.Popen = Popen
os.chdir(here/"verify")
sys.path.insert(0, str(here/"verify"))
sys.argv = [str(here/"verify"/f"{name}.py"), *sys.argv[3:]]
runpy.run_path(sys.argv[0], run_name="__main__")
