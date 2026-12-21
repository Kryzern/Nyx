"""Read-only check for a completed, explicitly releasable, single-GPU Colab job."""
import json
import os
from pathlib import Path
import subprocess
import time

import psutil


def gpu_sample():
    def query(kind, keys):
        return subprocess.check_output(
            ["nvidia-smi", f"--query-{kind}={keys}", "--format=csv,noheader,nounits"],
            text=True, timeout=5).strip().splitlines()

    utilization, = query("gpu", "utilization.gpu")
    contexts = {}
    for line in query("compute-apps", "pid,used_memory"):
        pid, mib = map(int,line.split(","))
        process = psutil.Process(pid)
        cmd = process.cmdline()
        modules = {"ipykernel_launcher", "ipykernel", "colab_kernel_launcher",
                   "google.colab._kernel"}
        kernel = any(arg == "-m" and cmd[i+1] in modules for i,arg in enumerate(cmd[:-1]))
        kernel |= len(cmd)>1 and Path(cmd[1]).name in {m+".py" for m in modules}
        cpu = process.cpu_times()
        # Exclude the short-lived nvidia-smi child by inspecting after both queries.
        children = [p for p in process.children() if p.status() != psutil.STATUS_ZOMBIE]
        contexts[pid] = dict(created=process.create_time(), memory=mib, cpu=cpu.user+cpu.system,
                             kernel=kernel, children=len(children))
    return int(utilization), contexts


def idle(samples, own_pid):
    """A parked Python kernel can own a CUDA context without running any kernels."""
    if len(samples) < 3:
        return False
    first = samples[0][1]
    for util, processes in samples:
        if util != 0 or processes.keys() != first.keys():
            return False
        for pid, record in processes.items():
            before = first[pid]
            if (record["created"] != before["created"] or record["memory"] != before["memory"]
                    or record["memory"] > 768 or record["children"]):
                return False
            if pid != own_pid and (not record["kernel"] or record["cpu"]-before["cpu"] > .15):
                return False
    return True


def check():
    root = Path("/content/nyx_ground")
    state = json.loads((root/"ground.json").read_bytes())
    if state["status"] != "complete" or state["run_id"] != (root/"run_id").read_text():
        return
    samples = [gpu_sample()]
    for _ in range(2):
        time.sleep(3)
        samples.append(gpu_sample())
    if idle(samples, os.getpid()):
        print("NYX_FINISHED", state["run_id"], state["files"]["best.pt"])
