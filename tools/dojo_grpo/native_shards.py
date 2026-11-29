"""Split one training wave across native Isaac workers, with one ordered batch for the policy."""
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.connection import Client, Listener
from pathlib import Path
import json
import os
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np


def write_json(path, data):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(data))
    pending.replace(path)


def append(path, record):
    with path.open("a") as stream:
        stream.write(json.dumps(record) + "\n")


def remember_mode(cfg, mode):
    if cfg.get("train_sim_processes", 1) > 1:
        write_json(Path(cfg["output"]) / "next-mode.json", mode)


def pack(values):
    if isinstance(values[0], dict):
        return {key: pack([row[key] for row in values]) for key in values[0]}
    if values[0] is None:
        if any(row is not None for row in values):
            raise ValueError("Inconsistent optional camera")
        return None
    if isinstance(values[0], list):
        return [item for row in values for item in row]
    return np.concatenate(values, axis=0)


def widths_for(total, n, group=8):
    if n > 0 and total % n == 0:
        return [total//n]*n
    groups=total//group
    split=n-groups
    if total%group==0 and group%2==0 and 0<split<groups:
        return [group]*(groups-split)+[group//2]*(2*split)
    raise ValueError("No group-aligned division for this worker count")


def parts(request, widths):
    field = {"reset": "layout_ids", "step": "actions"}.get(request["op"])
    if field and len(request[field]) != sum(widths):
        raise ValueError("Unexpected number of training lanes")
    result = []
    start=0
    for size in widths:
        message = dict(request)
        if field:
            message[field] = request[field][start:start+size]
        if field == "layout_ids":
            group = request["group_size"]
            if max(group,size) % min(group,size):
                raise ValueError("Shard and group boundaries must align")
            message["group_size"] = min(group, size)
        result.append(message)
        start+=size
    return result


def merge_reset(replies, group, requested, mode="train"):
    obs = pack([r["obs"] for r in replies])
    audits = [r["audit"] for r in replies]
    merged = {field:pack([a[field] for a in audits]) for field in ("layout_ids","layouts","registered_success_conditions","physical_reset_replacements")}
    ids = merged["layout_ids"]
    retry = list(ids)
    for first in range(0, len(ids), group):
        slots = slice(first,first+group)
        if len(set(ids[slots])) != 1:
            # A half-group replaced an invalid layout. Retry the entire group on its replacement.
            replacement = next(i for i in ids[slots] if i != requested[first])
            retry[slots] = [replacement]*group
        elif len(set(merged["layouts"][slots])) != 1 or len(set(obs["task_descriptions"][slots])) != 1:
            raise ValueError("Different layout digests or instructions within one GRPO group")
    if retry != ids:
        return None, retry
    states = obs["states"].reshape(-1,group,14)
    merged.update(mode=mode,group_size=group,requested_layout_ids=list(requested),
                  group_state_max_abs=float(np.abs(states-states[:,:1]).max()),objects=[a.get("objects") for a in audits])
    return {"obs":obs,"audit":merged}, None


def merge_step(replies):
    merged = {k:pack([p[k] for p in replies]) for k in ("obs","rewards","terminations","truncations","counts","success")}
    slow = max(replies, key=lambda x:x["trial_seconds"])
    merged.update(trial_seconds=slow["trial_seconds"], trial_profile=slow["trial_profile"])
    return merged


def spawn(cfg, script, tempdir, index, size, mode):
    root = Path(cfg["output"])
    suffix = "p" if mode == "train" else "eval-p"
    out = root.with_name(f"{root.name}-{suffix}{index}")
    out.mkdir(exist_ok=True)
    private = tempdir / str(index)
    private.mkdir()
    socket = private / "env.sock"
    shadow = dict(cfg, output=str(out), socket=str(socket), num_envs=size, train_sim_processes=1, eval_sim_processes=1)
    write_json(private / "config.json",shadow)
    argv = list(sys.argv[1:])
    argv[argv.index("--num_envs")+1] = str(size)
    argv[argv.index("--port")+1] = str(60800 + cfg["gpu"]*10 + index)
    pos = argv.index("--kit_args")+1
    opts = [f"--/app/userConfigPath={private}/user.config.json" if s.startswith("--/app/userConfigPath=") else s for s in argv[pos].split()]
    argv[pos] = " ".join(opts+[f"--/log/file={private}/kit.log"])
    env = dict(os.environ, DOJO_SHARD_PARENT_PID=str(os.getpid()), DOJO_GRPO_NATIVE_CONFIG=str(private/"config.json"), ROBODOJO_RUN_ID=f"{os.environ.get('ROBODOJO_RUN_ID','dojo')}-p{index}")
    with (out/"simulator.log").open("w") as log:
        proc = subprocess.Popen([sys.executable, "-uB", str(script), *argv],env=env,stdout=log,stderr=subprocess.STDOUT)
    return proc, socket, out


def exchange(worker, message, key, timeout=900):
    proc, address, output = worker
    deadline = time.monotonic()+timeout
    while True:
        if proc.poll() is not None:
            raise RuntimeError(f"{output.name} exited {proc.returncode} before {message['op']}")
        try:
            connection = Client(str(address), family="AF_UNIX",authkey=key)
            break
        except (FileNotFoundError, ConnectionRefusedError):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"{output.name} startup")
            time.sleep(.15)
    with connection:
        connection.send(message)
        if not connection.poll(max(0,deadline-time.monotonic())):
            raise TimeoutError(f"{output.name} {message['op']}")
        return connection.recv()


def stop(children):
    for proc, _, _ in children:
        if proc.poll() is None:
            proc.terminate()
    for proc, _, _ in children:
        try:
            proc.wait(8)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def serve(cfg, script, mode="train"):
    start = time.time()
    out = Path(cfg["output"])
    n = int(cfg[mode + "_sim_processes"])
    total = cfg["num_envs"] if mode == "train" else cfg["eval_envs_per_card"]
    group = cfg.get("training_group_size", 8) if mode == "train" else 1
    widths = widths_for(total, n, group)
    key = Path(cfg["authkey"]).read_bytes()
    address = cfg["socket"]
    workers = []
    reset_done = recorded = graceful = False
    completed = np.zeros(sum(widths), dtype=bool)
    actions_sent = 0
    request_time = wave_start = time.time()
    def terminate(*_):
        raise SystemExit(143)
    signal.signal(signal.SIGTERM, terminate)
    with tempfile.TemporaryDirectory(prefix=f"dojo-g{cfg['gpu']}-") as folder, ThreadPoolExecutor(n) as pool:
        try:
            for i,width in enumerate(widths):
                workers.append(spawn(cfg,script,Path(folder),i,width,mode))
            def call(messages):
                return list(pool.map(lambda pair:exchange(*pair,key), zip(workers,messages)))
            def progress(phase, **extra):
                write_json(out/"progress.json", dict(time=time.time(),mode=mode,phase=phase,processes=n,**extra))
            probes=call([{"op":"describe","mode":mode}]*n)
            pools=probes[0]["value"]["pools"]
            if not all(x.get("ok") and x["value"]=={"pools":pools,"num_envs":width} for x,width in zip(probes,widths)):
                raise ValueError("Simulator shard capacities or layout pools differ")
            pids=[p.pid for p,_,_ in workers]
            write_json(out/"active-shards.json",dict(time=time.time(),gpu=cfg["gpu"],widths=widths,pids=pids))
            progress("ready", pids=pids)
            with Listener(address,family="AF_UNIX",authkey=key) as listener:
                os.chmod(address,0o600)
                while True:
                    with listener.accept() as conn:
                        msg=conn.recv()
                        op=msg["op"]
                        try:
                            if op=="describe":
                                value=dict(pools=pools,num_envs=sum(widths))
                            elif op=="close":
                                conn.send(dict(ok=True,value=None))
                                graceful=True
                                return 0
                            elif op=="reset" and (reset_done or msg["mode"]!=mode):
                                remember_mode(cfg,msg["mode"])
                                conn.send(dict(ok=False,restart_native=True))
                                graceful=True
                                return 75
                            elif op=="set_capture_mode" and not workers:
                                value={"capture_every_action":bool(msg["capture_every_action"])}
                            elif op in ("reset","step","set_capture_mode"):
                                original=msg
                                pending=out/("retry-layouts.json" if mode=="train" else "eval-retry-layouts.json")
                                if op=="reset":
                                    request_time=time.time()
                                    if pending.is_file():
                                        saved=json.loads(pending.read_text())
                                        if saved["request_id"]==msg["request_id"]:
                                            msg=dict(msg,layout_ids=saved["layout_ids"])
                                replies=call(parts(msg,widths))
                                if any(p.get("restart_native") for p in replies):
                                    remember_mode(cfg,mode)
                                    conn.send(dict(ok=False,restart_native=True))
                                    return 75
                                for reply in replies:
                                    if not reply["ok"]:
                                        raise RuntimeError(reply.get("error","Native shard error"))
                                vals=[p["value"] for p in replies]
                                if op=="reset":
                                    value,retry=merge_reset(vals,msg["group_size"],msg["layout_ids"],mode)
                                    if retry:
                                        write_json(pending,dict(request_id=msg["request_id"],layout_ids=retry))
                                        remember_mode(cfg,mode)
                                        conn.send(dict(ok=False,restart_native=True))
                                        return 75
                                    value["audit"]["requested_layout_ids"]=list(original["layout_ids"])
                                    pending.unlink(missing_ok=True)
                                    write_json(out/"reset-audit.json",value["audit"])
                                    wave_start=time.time()
                                    progress("reset_complete",group_size=msg["group_size"],pids=[p.pid for p,_,_ in workers])
                                    reset_done=True
                                elif op=="step":
                                    value=merge_step(vals)
                                    actions_sent+=value["rewards"].shape[1]
                                    counts=list(map(int,value["counts"]))
                                    completed |= (value["terminations"] | value["truncations"]).any(axis=1)
                                    progress("chunk_complete",counts=counts,successes=int(np.sum(value["success"])))
                                    if completed.all() and not recorded:
                                        rows=[]
                                        durations=[]
                                        for _,_,dest in workers:
                                            for file,bucket in (("completed-waves.jsonl",rows),("timing.jsonl",durations)):
                                                with (dest/file).open("rb") as stream:
                                                    stream.seek(max(0,stream.seek(0,2)-65536))
                                                    last=json.loads(stream.read().splitlines()[-1])
                                                if last["time"]<request_time:
                                                    raise RuntimeError("Missing native record for this wave")
                                                bucket.extend(last["rows"] if file=="completed-waves.jsonl" else [last])
                                        if len(rows)!=sum(widths):
                                            raise RuntimeError("Incomplete native episode count")
                                        stamp=time.time()
                                        slow=max(durations,key=lambda t:t["action_seconds"]+t["observation_seconds"])
                                        context={"renderer":cfg.get("eval_renderer","native")} if mode=="eval" else {}
                                        append(out/"completed-waves.jsonl",dict(time=stamp,mode=mode,rows=rows,**context))
                                        append(out/"timing.jsonl",dict(slow,event="wave_complete",time=stamp,mode=mode,**context,processes=n,lanes_per_process=widths,reset_wall_s=wave_start-request_time,rollout_seconds=stamp-wave_start,seconds_with_startup=stamp-start))
                                        recorded=True
                                else:
                                    value=vals[0]
                            else:
                                raise ValueError(f"Unknown op {op}")
                            conn.send(dict(ok=True,value=value))
                            if op=="step" and recorded and actions_sent==cfg.get("training_wave_actions"):
                                # RLinf has received its final configured chunk. This generation would be recycled at the next reset.
                                list(pool.map(lambda w:close_worker(w,key),workers))
                                stop(workers)
                                workers.clear()
                        except Exception as exc:
                            conn.send(dict(ok=False,error=f"{type(exc).__name__}: {exc}"))
                            raise
        finally:
            if graceful:
                list(pool.map(lambda w: close_worker(w,key),workers))
            stop(workers)


def close_worker(worker,key):
    try:
        exchange(worker,{"op":"close","mode":"train"},key,timeout=4)
        worker[0].wait(timeout=4)
    except (OSError, EOFError, TimeoutError, RuntimeError, subprocess.TimeoutExpired):
        pass


def launch_if_requested(cfg, script):
    parent = os.environ.pop("DOJO_SHARD_PARENT_PID", None)
    if parent:
        # Linux simulation workers own GPU contexts. Release them even if the supervisor is killed.
        import ctypes
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:  # PR_SET_PDEATHSIG
            raise OSError(ctypes.get_errno(), "Could not link simulator lifetime to its supervisor")
        if os.getppid() != int(parent):
            raise SystemExit(0)
    n = int(cfg.get("train_sim_processes",1))
    hint = Path(cfg["output"]) / "next-mode.json"
    if n <= 1 or not hint.is_file():
        return
    mode = json.loads(hint.read_text())
    hint.unlink()
    if mode == "train" or (mode == "eval" and cfg.get("eval_sim_processes", 1) > 1):
        if os.environ.get("DOJO_PRIVATE_GPU_VIEW") != cfg["device_view"]["uuid"]:
            raise RuntimeError("Train simulators need the parent's private physical device")
        raise SystemExit(serve(cfg, script, mode))
