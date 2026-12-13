"""Annotate GPU telemetry for drawer training, retaining raw board readings."""
import os
import hashlib
import subprocess
from pathlib import Path
from statistics import median
import time


def _trainer(pid):
    proc = Path("/proc")/str(pid)
    try:
        return proc.stat().st_uid == os.getuid() and (proc/"cmdline").read_bytes().startswith(b"ray::SizeWorker")
    except OSError:
        return False


_VERSION = "580.178.04"
_NVML_SHA256 = "451ad740fe549ed7023570fda15ba2762f6fb29ea50afe468b0eb5e74246a4c1"


def official_board():
    """Run only the monitoring child with the verified matching NVML library."""
    folder = Path.home()/"maintenance"/("nvidia-"+_VERSION)/"monitor"
    try:
        if _VERSION not in Path("/proc/driver/nvidia/version").read_text().split():
            return {}
        lib = folder/"libnvidia-ml.so.1"
        if hashlib.sha256(lib.read_bytes()).hexdigest() != _NVML_SHA256:
            return {}
        lines = subprocess.check_output(
            ["/usr/bin/nvidia-smi", "-i","5,6","--query-gpu=index,memory.used,utilization.gpu",
             "--format=csv,noheader,nounits"], text=True,timeout=8,env=dict(os.environ,LD_LIBRARY_PATH=str(folder)))
        return {int(g): (int(m),int(u)) for g,m,u in (row.split(",") for row in lines.splitlines())}
    except (OSError,ValueError,subprocess.SubprocessError):
        return {}


def observe(board_rows):
    """Use recent process SM samples if the board reports zero on a busy rank."""
    display = list(board_rows)
    sources = {}
    fixed = official_board()
    if fixed.keys() == {5,6}:
        display=[]
        for index in (5,6):
            system=next((r for r in board_rows if r.partition(",")[0].strip()==str(index)), "")
            value=system.rpartition(",")[-1].strip()
            raw=int(value) if value.isdigit() else None
            mem,pct=fixed[index]
            display.append(f"{index}, {mem}, {pct}")
            sources[str(index)]=dict(source="verified_nvml",board_pct=pct,
                                     system_pct=raw,conflict=raw==0 and pct>0)
        return display,sources
    try:
        import pynvml as nv
        nv.nvmlInit()
    except Exception as exc:
        return display, {"monitor_error": type(exc).__name__}
    try:
        for slot,line in enumerate(board_rows):
            try:
                index,mem,board = [int(k) for k in line.split(",")]
                handle=nv.nvmlDeviceGetHandleByIndex(index)
                owners=[r.pid for r in nv.nvmlDeviceGetComputeRunningProcesses(handle) if _trainer(r.pid)]
                if len(owners)!=1:
                    sources[str(index)]={"source":"board","trainer_count":len(owners)}
                    continue
                since=time.time_ns()//1000 - 4_000_000
                points=nv.nvmlDeviceGetProcessUtilization(handle,since)
                values=[int(r.smUtil) for r in points if r.pid==owners[0] and
                        r.timeStamp>=since and 0<=r.smUtil<=100]
                sm=round(median(values),1) if values else None
                conflict=board==0 and sm is not None and sm>0
                if conflict:
                    display[slot]=f"{index}, {mem}, {int(round(sm))}"
                sources[str(index)]=dict(source="trainer_sm" if conflict else "board",
                    board_pct=board, trainer_sm_pct=sm, samples=len(values), conflict=conflict)
            except Exception as exc:
                sources[line.partition(",")[0]]={"source":"board","monitor_error":type(exc).__name__}
    finally:
        nv.nvmlShutdown()
    return display,sources


if __name__=="__main__":
    import json
    board=subprocess.check_output(
        ["nvidia-smi","-i","5,6","--query-gpu=index,memory.used,utilization.gpu",
         "--format=csv,noheader,nounits"],text=True,timeout=8).splitlines()
    display,sources=observe(board)
    print(json.dumps({"gpu_mib_util":display,"gpu_board_raw":board,"gpu_sources":sources}))
