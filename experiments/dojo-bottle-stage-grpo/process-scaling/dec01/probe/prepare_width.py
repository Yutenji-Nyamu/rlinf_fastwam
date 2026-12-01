"""Prepare a fresh in-place, one-round 64-lane trial from the earlier width runner."""
import json
from pathlib import Path


BUFFER = "gpu_found_lost_aggregate_pairs_capacity"
SWITCH = "width64_train_aggregate_pairs_capacity"


def read(path):
    return json.loads(path.read_bytes())


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Source differs at: {old.splitlines()[0]}")
    return source.replace(old, new)


def ordinary(step):
    return step > 2 and step % 10 != 0


def next_pair(latest):
    step = latest + 1
    while not (ordinary(step) and ordinary(step + 1)):
        step += 1
    return step


def recipe(probe):
    capacity = read(probe / "decision.json")["capacity"]
    comparisons = read(probe / "comparison.json")
    if not isinstance(capacity, int) or capacity <= 0 or set(comparisons) != {"5", "6"}:
        raise ValueError("Both GPU comparisons and a measured candidate are required")
    saving = {}
    for gpu, row in comparisons.items():
        if (row["chunks"] != 14 or row["candidate_highwater"]["aggregate_capacity"] != capacity
                or row["default_highwater"]["aggregate_capacity"] <= capacity
                or row["candidate_highwater"]["gpu_mem_found_lost_aggregate_pairs"] >= capacity
                or row["candidate_overflow"] or row["baseline_overflow"]
                or not row["same_rewards_success_counts_and_end"] or not row["same_stage_steps"]):
            raise ValueError(f"GPU{gpu} buffer replay did not pass")
        # The lower of the two process-level savings excludes other GPU users' allocations.
        measured = row["worker_saving_gib"]
        saving[gpu] = min(measured["reset"], measured["end"])
        if saving[gpu] <= 0:
            raise ValueError(f"No measured worker memory saving on GPU{gpu}")
    return {"capacity": capacity, "worker_saving_gib": saving}


def native_source(source):
    if SWITCH in source:
        return source
    old = "                self.env.reset(ids)"
    new = f'''                capacity = self.cfg.get("{SWITCH}") if self.mode == "train" else None
                if capacity is not None and self.env.sim is None:
                    from omegaconf import OmegaConf
                    OmegaConf.update(self.env.config, "physx.{BUFFER}", capacity, force_add=True)
                self.env.reset(ids)
                if capacity is not None:
                    if self.n != 16:
                        raise RuntimeError("Expected a 16-lane training shard")
                    import omni.usd
                    from pxr import PhysxSchema, UsdPhysics
                    stage = omni.usd.get_context().get_stage()
                    scene, = [p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
                    actual = int(PhysxSchema.PhysxSceneAPI(scene).GetGpuFoundLostAggregatePairsCapacityAttr().Get())
                    if actual != capacity:
                        raise RuntimeError(f"Expected PhysX capacity {{capacity}}, read {{actual}}")
                    (self.output / "width64-capacity.json").write_text(json.dumps(
                        dict(capacity=actual, time=time.time(), width=self.n, mode=self.mode)))'''
    result = replace_once(source, old, new)
    compile(result, "native_entry.py", "exec")
    return result


def width_source(source):
    source = replace_once(source, "from omegaconf import OmegaConf",
        "from omegaconf import OmegaConf\nfrom prepare_width import native_source, next_pair, ordinary, recipe")
    # Each outer native config reaches all children, while the reset applies the option to training only.
    source = replace_once(source, '            cfg["num_envs"]=width', f'''            cfg["num_envs"]=width
            if width == 64:
                cfg["{SWITCH}"] = read(trial/"prepared.json")["capacity"]
            else:
                cfg.pop("{SWITCH}", None)''')
    # Width32 currently has no setting. Checking this before switching protects the original value.
    block = source[source.index("def prepare():"):source.index("def new_checkpoint(target):")]
    replacement = f'''def prepare():
    result = recipe(trial.parent / "dojo-physx-buffer56")
    if (trial / "prepared.json").exists() and (trial / "queued.json").exists():
        raise RuntimeError("This one-shot already has a queue receipt")
    for directory in (formal,owner):
        for gpu in (5,6):
            cfg = read(directory / f"native-g{{gpu}}.json")
            if cfg["num_envs"] != 32 or "{SWITCH}" in cfg:
                raise ValueError("Expected the unmodified 32-lane control")
    set_width(32,dry=True)
    worker = formal / "source/rlinf/workers/rollout/hf/huggingface_worker.py"
    if "from .dojo_split_policy import predict_for_worker" not in worker.read_text():
        raise RuntimeError("The earlier tested split-policy integration is missing")
    entry = formal / "source/tools/dojo_grpo/native_entry.py"
    old = entry.read_text()
    revised = native_source(old)
    if revised != old:
        atomic(entry, revised)
    result.update(time=time.time(),from_per_gpu=32,to_per_gpu=64,model_microbatch=32,
                  episodes=256,keep_gain_fraction=.05,minimum_headroom_mib=2048)
    put(trial / "prepared.json", result)
    return result


'''
    source = replace_once(source, block, replacement)
    source = replace_once(source, "target=max(2,latest)", "target=next_pair(latest)")
    source = replace_once(source, 'or not archive_finished(read(mark)["step"])',
        'or not (ordinary(read(mark)["step"]) and ordinary(read(mark)["step"]+1))')
    source = replace_once(source, 'if max(a["sampled_peak_gib"].values())+4*3.138+2>=79.65:', '''used = a["sampled_peak_gib"]
        # Width16 minus width8 was previously measured at 3.138 GiB per worker.
        # The earlier full-stack 64 attempt saw 2373/2001 MiB free at its busiest sample.
        old_free_mib = {"5": 2373, "6": 2001}
        estimated = {g: min(79.65-used[g]-4*3.138, old_free_mib[g]/1024)
                     +4*cfg["worker_saving_gib"][g] for g in ("5","6")}
        put(trial/"headroom-estimate.json", estimated)
        if min(estimated.values()) < cfg["minimum_headroom_mib"]/1024:''')
    source = replace_once(source, '        b=measure(completed,64,since=switched)', '''        for gpu in (5,6):
            for index in range(4):
                row=read(formal/f"native-g{gpu}-p{index}/width64-capacity.json")
                if row["capacity"] != cfg["capacity"] or row["time"] < switched or row["width"] != 16:
                    raise RuntimeError(f"Missing fresh native capacity readback on GPU{gpu} shard {index}")
        b=measure(completed,64,since=switched)''')
    compile(source, "width_trial.py", "exec")
    return source


if __name__ == "__main__":
    target = Path(__file__).resolve().parent
    original = Path.home() / "deployment-20261130/dojo-width64-56/width_trial.py"
    (target / "width_trial.py").write_text(width_source(original.read_text()))
