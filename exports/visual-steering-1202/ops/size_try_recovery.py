"""Apply the queued teacher to one reviewed baseline failure and update its normal pool receipt."""
import argparse
import fcntl
from pathlib import Path

from size_dev_recovery import read, save
from size_feedback_round import completed_results, process, snapshot
from size_recovery_moves import held_release_entry
from size_runtime import OUT


def run(branch, seed, card, from_held_endpoint=False):
    base = OUT / "feedback" / "base"
    index = read(base / "inputs.json")
    source = OUT / "evaluation96" / "base" / "formal" / branch / f"seed-{seed}"
    item = next(x for x in index["items"] if str(source) in x["origins"] and not x["success"])
    case = base.parent / "cases" / item["scene"]
    case.mkdir(parents=True, exist_ok=True)
    with (case / "retry.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt = case / "feedback.json"
        if receipt.exists() and read(receipt)["status"] == "recovered":
            return read(receipt)
        entry = held_release_entry(source, item["entry"])
        if from_held_endpoint:
            if entry["reason"] != "held_at_policy_endpoint":
                raise ValueError("Expected correct row geometry and an elevated block at the recorded failure")
        save(case / "transfer-entry.json", dict(source=str(source), entry=entry, gpu=card))
        result = process(dict(item, entry=entry, origins=[str(source)]), case.parent, card)
        save(receipt, result)
    with (base / "snapshot.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        items = index["items"]
        snapshot(base, items, completed_results(case.parent, items), sum(len(i["origins"]) for i in items))
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("branch", choices=("A", "B"))
    cli.add_argument("seed", type=int)
    cli.add_argument("gpu", type=int, choices=(5, 6))
    cli.add_argument("--held-endpoint", action="store_true")
    args = cli.parse_args()
    print(run(args.branch, args.seed, args.gpu, args.held_endpoint)["status"], flush=True)
