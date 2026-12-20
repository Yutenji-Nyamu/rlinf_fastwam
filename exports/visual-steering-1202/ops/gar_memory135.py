"""Read live GPU memory in MiB. Keep the original CLI as a fallback."""
import atexit
from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess
import threading
import time


def cli(card, field):
    return int(subprocess.check_output(
        ["nvidia-smi", "-i", str(card), f"--query-gpu=memory.{field}",
         "--format=csv,noheader,nounits"], text=True).strip())


_lock = threading.Lock()
_stats = {}


@atexit.register
def report():
    for (card, field), values in _stats.items():
        print("gar_memory135", json.dumps(dict(card=card, field=field, **values)), flush=True)


@lru_cache(None)
def _device(card):
    import pynvml as nv
    nv.nvmlInit()
    try:
        handle = nv.nvmlDeviceGetHandleByIndex(card)
        scope = os.environ.get("RLINF_OPENDW_GPU_SCOPE_MANIFEST")
        if scope:
            manifest = json.loads(Path(scope).read_bytes())
            uuid = nv.nvmlDeviceGetUUID(handle)
            if isinstance(uuid, bytes):
                uuid = uuid.decode()
            if int(manifest["physical_gpu"]) != card or uuid != manifest["gpu_uuid"]:
                raise RuntimeError("Unexpected NVML device")
    except Exception:
        nv.nvmlShutdown()
        raise
    atexit.register(nv.nvmlShutdown)
    return nv, handle


def read_mib(card, field):
    card = int(card)
    if card not in (5, 6) or field not in ("used", "free"):
        raise ValueError("Expected GAR physical device and memory field")
    with _lock:
        nv, handle = _device(card)
    # v2 separates reserved memory on the measured driver. Never cache a reading.
    info = nv.nvmlDeviceGetMemoryInfo(handle, version=nv.nvmlMemory_v2)
    value = getattr(info, field)
    if not 0 <= value <= info.total or not info.total:
        raise ValueError("Invalid NVML memory counters")
    return (value + (1 << 20) - 1) >> 20


def live(card, field, limit=None):
    start = time.perf_counter()
    fallback = False
    try:
        try:
            value = read_mib(card, field)
            if limit is None or abs(value - limit) > 1:
                return value
        except Exception:
            pass
        fallback = True
        return cli(card, field)
    finally:
        row = _stats.setdefault((int(card), field), dict(reads=0, cli=0, seconds=0.))
        row["reads"] += 1
        row["cli"] += int(fallback)
        row["seconds"] += time.perf_counter() - start
