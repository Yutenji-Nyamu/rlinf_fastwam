"""Use the existing checkpoint owner for one independent velocity-writeback trial."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

from velocity_pair import prepare, replace_one


def module_at(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def paths(home):
    return home / "dojo-thread-study56", home / "dojo-velocity-pair56"


def stage(home):
    source, root = paths(home)
    if (root / "queued.json").exists():
        return status(home)
    if not root.exists():
        prepare(source, root)
    if not (root / "velocity_probe.py").is_file() or "from velocity_probe import install" not in (root / "trial_entry.py").read_text():
        raise RuntimeError("Incomplete velocity A/B staging")
    text = (source / "queue_ab.py").read_text()
    text = replace_one(text, 'str(study/"job.py")', 'str(study/"velocity_pair.py")')
    # The prior control trial owns its reserved checkpoint even when both are armed now.
    # The original queue still chooses current checkpoint + 1 if production is farther on.
    text = replace_one(text, "step=latest()+1", 'step=max(latest()+1,read(root/"earliest.json")["step"])')
    compile(text, "queue_ab.py", "exec")
    (root / "queue_ab.py").write_text(text)
    current = queue(home)
    if current.q.plan["gpus"] != [5, 6] or str(current.formal / "source") != current.q.plan["training_source"]:
        raise ValueError("Unexpected production route or GPU pair")
    return {"staged": True, "latest": current.latest(), "root": str(root)}


def queue(home):
    _, root = paths(home)
    common = home / "dojo-eval-reset56"
    sys.path.insert(0, str(common))
    module_at("trained_pair", common / "trained_pair.py")
    owner = module_at("queue_after_checkpoint", common / "queue_after_checkpoint.py")
    module_at("ab_runner", root / "ab_runner.py")
    dispatcher = module_at("queue_ab", root / "queue_ab.py")
    if dispatcher.q is not owner or dispatcher.root != root or str(root) not in dispatcher.hook:
        raise RuntimeError("Wrong checkpoint dispatcher")
    return dispatcher


def arm(home):
    _, root = paths(home)
    if (root / "queued.json").is_file():
        return status(home)
    dispatcher = queue(home)
    control = home / "dojo-control-pair56" / "queued.json"
    if not control.is_file():
        raise FileNotFoundError("The control comparison needs its checkpoint slot first")
    after_control = int(json.loads(control.read_bytes())["step"]) + 1
    dispatcher.save(root / "earliest.json", {"step": after_control})
    result = dispatcher.arm()
    assert dispatcher.read(root / "queued.json")["step"] >= after_control
    return result


def status(home):
    _, root = paths(home)
    if not (root / "queue_ab.py").is_file():
        return {"staged": False}
    return queue(home).status()


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("action", choices=["stage", "arm", "status"])
    args.add_argument("--home", type=Path, default=Path(__file__).resolve().parent.parent)
    config = args.parse_args()
    out = {"stage": stage, "arm": arm, "status": status}[config.action](config.home.resolve())
    print(json.dumps(out))
