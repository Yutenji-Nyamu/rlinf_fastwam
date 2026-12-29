"""Rebuild and check the 186 native-X panel. Standard library only, no simulator or GPU."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
GAR = HERE.parent

PANEL = HERE / "native48.json"


def read(path):
    return json.loads(path.read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def noise_seed(task, seed, call):
    encoded = f"{task}:{seed}:{call}".encode()
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "big") % (2**63 - 1)


def build():
    sys.path.insert(0, str(GAR))
    from halfselect182 import select
    banks = read(GAR / "banks182.json")
    frozen = read(GAR / "halfseeds182.json")
    require(select(read(GAR / "splits182.json"), banks) == frozen, "panel drift")
    delta = read(GAR / "archive185/delta185-sealed.json")
    additions = {tuple(map(int, key.removeprefix("repair185-").split("-")))
                 for volume in delta["files"].values() for key in volume.get("keys", [])}
    require(len(additions) == 86 and len(banks) == 5, "unexpected cohort")
    tasks = []
    for t, (b, p) in enumerate(zip(banks, frozen, strict=True)):
        name = p["task"]
        by_seed = {seed: (episode, layout) for seed, episode, layout in b["ordered"]}
        require(len(by_seed) == 192 and len(set(p["seeds"])) == 48, name)
        cases = []
        for seed, mark in zip(p["seeds"], p["marks"], strict=True):
            episode, layout = by_seed[seed]
            cases.append([seed, episode, layout, mark, (t, seed) in additions,
                          str(noise_seed(name, seed, 1))])
        tasks.append(dict(task=name, bank_sha256=p["sha256"], cases=cases))
    return dict(
        version="186-native-X-48-v1",
        weights=read(GAR / "baselines183/environments.json")["upstream"]["xvla"],
        source="2toinf/X-VLA@e43cebae92628eb667f4c8b273bffd85e0127c0f",
        policy=dict(domain_id=6, dtype="float32", views=["head", "left", "right"],
                    instruction="bank.by_seed[seed].text", horizon=30, denoise=10,
                    action_type="ee", close_if_above=0.7, preview=False, guidance=False,
                    step_limit="episode.limit", post_check_physics_steps=200),
        columns=["seed", "sentence_from_episode", "layout_sha256", "mark182",
                 "added_in_185_recovery", "noise_seed_call_1_decimal"],
        tasks=tasks,
    )


def check_bank(task, path):
    """Optional check of a mounted full lab bank. The public list only holds hashes."""
    bank = read(path)
    def digest(data):
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    require(bank["task"] == task["task"] and len(set(bank["seeds"])) == 192, path)
    require(digest(bank["by_seed"]) == bank["sha256"] == task["bank_sha256"], path)
    for seed, ep, layout, *_ in task["cases"]:
        row = bank["by_seed"][str(seed)]
        require(seed in bank["seeds"] and row["text"] and int(row["training_episode"]) == ep, seed)
        require(digest(row.get("initial_xyz", row.get("layout"))) == layout, seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="refresh the local manifest")
    parser.add_argument("--tasks", type=Path, help="optional <task>/bank.json root")
    args = parser.parse_args()
    panel = build()
    if args.tasks:
        for task in panel["tasks"]:
            check_bank(task, args.tasks / task["task"] / "bank.json")
    if args.write:
        PANEL.write_text(json.dumps(panel, separators=(",", ":")) + "\n", encoding="utf-8")
    require(read(PANEL) == panel, "manifest mismatch")
    for task in panel["tasks"]:
        rows = task["cases"]
        print(task["task"], len(rows), "outside GAR185 pool",
              sum(row[3] == "new" and not row[4] for row in rows))
    print("lab banks checked" if args.tasks else "metadata only", "no rollouts")
