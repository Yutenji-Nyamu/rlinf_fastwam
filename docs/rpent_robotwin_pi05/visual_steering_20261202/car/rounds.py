"""Build six matched checks from the inventory. --audit only replays old scores."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def checks(panel, guest):
    # No dependence on scores, model, or algorithm under test.
    index = {t["task"]: t for t in panel["tasks"]}
    anchors = [t["task"] for t in read(ROOT.parent / "gar" / "halfseeds182.json")]
    if len(anchors) != 5 or guest in anchors or guest not in index:
        raise ValueError("expected five reference tasks and a different guest")
    groups = [index[t] for t in anchors + [guest]]
    for item in groups:
        if item["split"] != "pool":
            raise ValueError("test task excluded: " + item["task"])
        ids = item["seeds"]
        if len(set(ids)) != 48 or len(ids) != 48 or not item["bank_sha256"]:
            raise ValueError("requires 48 verified scenes: " + item["task"])
    rounds = []
    for j in range(0, 48, 8):
        block = {t["task"]: t["seeds"][j:j+8] for t in groups}
        rounds.append(dict(block=len(rounds)+1, reference={t: block[t] for t in anchors},
                           validation={guest: block[guest]}))
    return dict(version=panel["version"], bank_sha256={t["task"]: t["bank_sha256"] for t in groups},
                batches=rounds)


def audit(plan):
    # The historical policies were evaluated only on the five reference tasks.
    old = ROOT.parent / "gar" / "pi187"
    names = ["抽屉", "交接", "提篮", "双罐", "扫码"]
    fifty = {(names.index(r["task"]), r["seed"]): r["astra"]
             for r in read(old / "all240-188.json")}
    hundred = {(r["task"], r["seed"]): r["original"]["success"]
               for r in read(old / "traces192.json")["rows"]}
    last = {(r[0], r[1]): r[4] for r in read(ROOT / "evidence.json")["rows"]}
    batches = [[(i, s) for i, ids in enumerate(b["reference"].values()) for s in ids]
               for b in plan["batches"]]
    all_keys = [k for keys in batches for k in keys]
    if len(set(all_keys)) != 240 or not (set(all_keys) == fifty.keys() == hundred.keys() == last.keys()):
        raise ValueError("inconsistent task/seed pairs")
    print("block   n    50k  100k  150k    50-100 +/-    100-150 +/-")
    for label, keys in zip([1, 2, 3, 4, 5, 6, "all"], batches + [all_keys]):
        wins = [sum(run[k] for k in keys) for run in (fifty, hundred, last)]
        changes = [(sum(a[k] < b[k] for k in keys), sum(a[k] > b[k] for k in keys))
                   for a, b in ((fifty, hundred), (hundred, last))]
        print(f"{label!s:>5} {len(keys):3}", *(f"{w:5}" for w in wins),
              *(f"{gain:9}/{loss:<3}" for gain, loss in changes))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inventory", type=Path, default=ROOT / "panel.json")
    ap.add_argument("--guest", default="blocks_ranking_size")
    ap.add_argument("--audit", action="store_true", help="recount legacy results after selection")
    ap.add_argument("--save", type=Path, help="new file for the six batches, no scores")
    args = ap.parse_args()
    plan = checks(read(args.inventory), args.guest)
    if args.save:
        with args.save.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(plan, f, indent=1)
            f.write("\n")
    if args.audit:
        audit(plan)
    elif not args.save:
        print(json.dumps(plan, indent=1))
