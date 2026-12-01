"""Run the frozen policy once via the previously exercised pose-checkpoint handoff."""
import importlib.util
import json
from pathlib import Path


def arm():
    study = Path(__file__).resolve().parent
    previous = study.parent / "dojo-pose-sync56"
    spec = importlib.util.spec_from_file_location("previous_pose_slot", previous/"slot.py")
    scheduler = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scheduler)
    scheduler.ROOT = study
    scheduler.PRELUDE = previous
    receipt = scheduler.arm()
    if "after_camera_checkpoint" in receipt:
        receipt["after_pose_checkpoint"] = receipt.pop("after_camera_checkpoint")
    return receipt


if __name__ == "__main__":
    print(json.dumps(arm()))
