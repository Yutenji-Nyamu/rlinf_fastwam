"""Install the step-local bottle predicate in an existing Dojo GRPO deployment."""
import argparse
import json
import os
from pathlib import Path
import time

MARKER = "train-reuse-bottle-step"
HOOK = """    from bottle_reward_step import set_train_step_cache
    data["reuse_bottle_step"] = set_train_step_cache(
        loop.env.reward_manager, loop.mode == "train" and (root / "train-reuse-bottle-step").is_file()
    )
"""
ANCHOR = "    loop.geometry_receipt = data\n"


def atomic_write(path, content):
    temp = path.with_name(path.name+".step-cache-next")
    temp.write_bytes(content)
    os.chmod(temp, path.stat().st_mode & 0o777 if path.is_file() else 0o640)
    temp.replace(path)


def install(run, payload):
    plan = json.loads((run/"plan.json").read_bytes())
    if plan["task"] != "put_bottles_into_dustbin" or plan["gpus"] != [5,6]:
        raise ValueError("Expected the active bottle run on 5/6")
    source = Path(plan["training_source"])/"tools/dojo_grpo"
    geometry = source/"bottle_geometry.py"
    original = geometry.read_text()
    if original.count(ANCHOR) != 1:
        raise ValueError("Unknown native bottle geometry configuration")
    updated = original if HOOK in original else original.replace(ANCHOR, HOOK+ANCHOR)
    module = (payload/"step_cache.py").read_text()
    compile(module, "bottle_reward_step.py", "exec")
    compile(updated, str(geometry), "exec")
    if original != updated:
        backup = payload/"bottle_geometry.before_step_cache.py"
        if not backup.exists():
            backup.write_text(original)
    atomic_write(source/"bottle_reward_step.py", module.encode())
    if original != updated:
        atomic_write(geometry, updated.encode())
    # This switch is read once at native reset, where the other geometry switches are read.
    marker = run/MARKER
    if not marker.exists():
        atomic_write(marker, b"Reuse geometry during one bottle-task training reward step.\n")
    return dict(enabled=marker.is_file(), time=time.time())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("deployment",type=Path)
    args=parser.parse_args()
    print(json.dumps(install(args.deployment,Path(__file__).resolve().parent)))
