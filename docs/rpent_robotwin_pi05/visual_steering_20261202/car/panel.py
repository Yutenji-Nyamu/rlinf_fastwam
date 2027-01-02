"""Read-only CAR inventory and proposed study split. Never schedules jobs."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GAR = ROOT.parent / "gar"
SORT = "blocks_ranking_size"
# Proposal for this study only. Choose before development and version any change.
# Eight names overlap UniCraft Table 5. Keep scan and size ranking for development.
TEST = {
    "handover_mic", "place_bread_basket", "move_pillbottle_pad", "place_a2b_left",
    "place_empty_cup", "place_fan", "place_mouse_pad", "stack_bowls_three",
    "stack_bowls_two", "turn_switch",
}


def read(file):
    return json.loads(file.read_bytes())


def require(condition, label):
    if not condition:
        raise ValueError(label)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def new48(ids, training):
    # Preserve the screening order. Do not inspect any policy outcome.
    old = set(training)
    return [s for s in ids if s not in old][:48]


def inspect_store(folder, info, fixed):
    """Validate one mounted bank, returning no seeds when the bank is incomplete."""
    task = info["task"]
    demo = read(folder / "training.json")
    require(digest(demo) == info["training_sha256"], task + " instructions changed")
    training = [r["seed"] for r in demo]
    require(len(set(training)) == len(training) == 50, task)
    path = folder / "bank.json"
    if not path.is_file():
        require(not fixed, task + " missing reference bank")
        return [], ""
    bank = read(path)
    records = bank["by_seed"]
    ids = bank["seeds"]
    sha = digest(records)
    require(bank["task"] == task and sha == bank["sha256"], task + " bank mismatch")
    if info["bank_n"]:
        require(info["bank_sha256"] == sha, task + " changed bank")
    require(len(ids) == len(set(ids)) and set(map(str, ids)) == set(records), task)
    require(set(bank["training_seeds"]) == set(training), task + " training seeds")
    fresh = new48(ids, training)
    if not fixed:
        require(fresh == sorted(fresh) and all(s > max(training) for s in fresh), task)
    target = fixed or fresh
    if len(target) < 48:
        return [], ""
    for seed in target:
        rec = records[str(seed)]
        require(rec["text"].strip() and (rec.get("initial_xyz") or rec.get("layout")), task)
        require(all(rec["expert"][k] for k in ("play_once", "plan_success", "check_success")), task)
    return target, sha


def make_panel(snapshot, dev, ranking, tasks_dir=None):
    inventory = snapshot["inventory"]
    names = [r["task"] for r in inventory]
    require(len(set(names)) == len(names) == 50 and names[:5] == list(dev), "task order")
    require(SORT in names[5:] and TEST <= set(names) - set(dev) - {SORT}, "study split")
    items = []
    for info in inventory:
        task = info["task"]
        group = "test" if task in TEST else "pool"
        bank_sha = info.get("bank_sha256", "")
        if task in dev:
            seeds = dev[task]["seeds"]
            require(bank_sha == dev[task]["sha256"], task)
        elif task == SORT:
            require(bank_sha == ranking["sha256"], task)
            seeds = new48(ranking["ids"], ranking["train_ids"])
            require(len(seeds) == 48, task)
        else:
            seeds = []
        if tasks_dir is not None:
            seeds, bank_sha = inspect_store(tasks_dir / task, info, seeds)
        require(not seeds or len(set(seeds)) == len(seeds) == 48, task)
        items.append(dict(task=task, split=group, n=len(seeds), missing=48-len(seeds),
                          bank_sha256=bank_sha, seeds=seeds))
    return items


def report(snapshot, panel):
    expected = {(i, s) for i, t in enumerate(panel[:5]) for s in t["seeds"]}
    rows = snapshot["rows"]
    require(len(rows) == 240 and {tuple(x[:2]) for x in rows} == expected, "paired keys")
    direct = [r for r in rows if r[7] is not None]
    require(len(direct) == 84, "historical direct subset")
    print("scene slots", sum(t["n"] for t in panel), "/ 2400", Counter(t["split"] for t in panel))
    print("150k auto, privileged, joint, joint calls", [sum(x[i] for x in rows) for i in (2,3,4,5)])
    print("matched direct, joint, direct calls, joint calls", [sum(x[i] for x in direct) for i in (7,4,8,5)])
    print("matched direct x joint", dict(sorted(Counter((x[7],x[4]) for x in direct).items())))
    print("joint did not complete where direct did", [(x[0],x[1]) for x in direct if x[7] and not x[4]])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks-dir", type=Path, help="existing multi181/tasks, read only")
    ap.add_argument("--save", type=Path, help="save an inventory to a new path, including pending tasks")
    ap.add_argument("--require-all", action="store_true", help="fail unless all 50 mounted banks are available")
    opt = ap.parse_args()
    data = read(ROOT / "evidence.json")
    names = [row["task"] for row in data["inventory"]]
    with (GAR / "aux181_tasks.csv").open(encoding="utf-8-sig") as file:
        require(set(names) == {r["task"] for r in csv.DictReader(file)}, "50 tasks")
    dev = {v["task"]:v for v in read(GAR / "halfseeds182.json")}
    ranks = read(GAR / "seed181.json")[SORT]
    panel = make_panel(data, dev, ranks, opt.tasks_dir)
    report(data, panel)
    if opt.require_all and (not opt.tasks_dir or any(x["missing"] for x in panel)):
        ap.error("requires a complete, verified 50 x 48 bank")
    if opt.save:
        with opt.save.open("x", encoding="utf-8", newline="\n") as out:
            json.dump(dict(version="car-plan-0.2", tasks=panel), out, ensure_ascii=False, indent=1)
            out.write("\n")


if __name__ == "__main__":
    main()
