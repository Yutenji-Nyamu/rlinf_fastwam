"""Yield the known bottle GRPO pair to size ranking and resume that exact run."""
import argparse
import fcntl
import os
from pathlib import Path
import signal
import sys
import time

from terminal_grpo_queue_1204 import B, INDEX, NEW, OWNER, QUEUE, read, save

sys.path.insert(0, str(QUEUE / "ops"))
from common import same, exact_signal

STATE = B / "size-ranking-1207"
HOLD = STATE / "grpo-handoff.json"
GATE = NEW / "primary-retry"
RUN = Path("/data2/chenyiteng/results/bottle-terminal-fp32-56/bottles-stage-grpo")


def checkpoint():
    for marker in sorted(RUN.glob("checkpoints/global_step_*/dojo-complete.json"),
                         key=lambda p: int(p.parent.name.split("_")[-1]), reverse=True):
        folder = marker.parent
        ranks = [folder / f"actor/local_shard_checkpoint/checkpoint_rank_{r}.pt" for r in (0, 1)]
        if all(p.is_file() and p.stat().st_size > 0 for p in ranks):
            return folder
    raise RuntimeError("No complete checkpoint with both actor shards")


def verified(who, entrypoint, directory):
    if who["uid"] != os.getuid() or not same(who):
        raise RuntimeError("Registered process changed")
    args = Path(f"/proc/{who['pid']}/cmdline").read_bytes().split(b"\0")
    if os.fsencode(directory) not in args or not any(a.endswith(os.fsencode("/"+entrypoint)) for a in args):
        raise RuntimeError("Unexpected registered process")


def pause():
    STATE.mkdir(exist_ok=True)
    if HOLD.is_file() and read(HOLD)["state"] == "paused":
        return read(HOLD)
    cp = checkpoint()
    with (QUEUE / "priority-handoff.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        owner = read(OWNER / "identity.json")
        gate = read(GATE / "identity.json")
        assert read(OWNER / "plan.json")["training_source"] == str(NEW / "source")
        assert read(OWNER / "active-primary-gate.json")["identity"] == gate
        assert all(read(INDEX)["slots"][str(g)]["owner"] == str(OWNER) for g in (5, 6))
        verified(owner, "pair_owner.py", OWNER)
        verified(gate, "pair_gate.py", GATE)
        info = dict(state="releasing", checkpoint=str(cp), owner=owner, gate=gate, time=time.time())
        save(HOLD, info)
        exact_signal(gate, signal.SIGTERM)
        exact_signal(owner, signal.SIGTERM)
    end = time.monotonic() + 120
    while same(owner) or same(gate):
        if time.monotonic() > end:
            raise TimeoutError("Waiting for the registered GRPO processes to release the pair")
        time.sleep(1)
    info.update(state="paused", checkpoint=str(checkpoint()), released_at=time.time())
    save(HOLD, info)
    route=read(B/"terminal-grpo-queue.json")
    route.update(state="paused_after_complete_checkpoint", after="size-ranking-1207", resume=info["checkpoint"])
    save(B/"terminal-grpo-queue.json",route)
    return info


def resume():
    from omegaconf import OmegaConf
    from start_terminal_owner import start
    info = read(HOLD)
    if info["state"] == "resumed":
        return info
    assert info["state"] == "paused" and read(STATE/"complete.json")["complete"]
    assert read(OWNER/"plan.json")["training_source"] == str(NEW/"source")
    assert not same(info["owner"]) and not same(info["gate"])
    cp = checkpoint()
    config = OWNER/"config/formal.yaml"
    cfg = OmegaConf.load(config)
    cfg.runner.resume_dir = str(cp)
    temp = config.with_suffix(".size-next")
    OmegaConf.save(cfg,temp)
    temp.replace(config)
    archive = STATE/f"grpo-control-{info['owner']['start']}"
    archive.mkdir(exist_ok=True)
    # Existing owner creates per-attempt logs exclusively.
    names=["released.json","registered.json","status.json","driver-identity.json","formal-driver-identity.json",
           "formal-driver.log","formal-retry.log","first-resumed-update.json","simulator-retry.json"]
    for g in (5,6):
        names.extend(f"native-g{g}{suffix}" for suffix in (".log","-identity.json","-child.json","-generation.json"))
    for name in names:
        src=OWNER/name
        if src.exists() and not (archive/name).exists():
            src.rename(archive/name)
    release = GATE/"released.json"
    prior_release = read(release) if release.is_file() else None
    started = start()
    if prior_release and prior_release.get("phase")=="OPERATOR_STOP" and same(started["watcher"]):
        if release.is_file() and read(release)==prior_release:
            release.rename(archive/"previous-gate-release.json")
    info.update(state="resumed", checkpoint=str(cp), resumed=started)
    save(HOLD,info)
    route=read(B/"terminal-grpo-queue.json")
    route.update(state="running", resume=str(cp), resumed_after="size-ranking-1207")
    save(B/"terminal-grpo-queue.json",route)
    return info


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action", choices=("pause","resume"))
    print(pause() if p.parse_args().action=="pause" else resume(), flush=True)
