"""Verify downloaded GAR 182 midpoint assets, then reproduce the paired result.

Pass the local evaluation directory and, optionally, the model's
gar182-h160-100000 directory. No network or simulator is required.
"""
from pathlib import Path
from collections import Counter, defaultdict
from zipfile import ZipFile
import argparse
import csv
import hashlib
import json


def verify(evaluation, model=None):
    index = json.loads(Path(__file__).with_name("hub182_manifest.json").read_bytes())
    checked = 0
    for obj in index["files"]:
        if obj["kind"] == "eval":
            file = evaluation / obj["name"]
        elif model is not None:
            file = model / obj["name"].split("gar182-h160-100000/")[1]
        else:
            continue
        digest = hashlib.sha256()
        with file.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
        if file.stat().st_size != obj["bytes"] or digest.hexdigest() != obj["sha256"]:
            raise ValueError(file.name)
        checked += 1
    if checked != (12 if model is None else 17):
        raise ValueError("Unexpected asset count")
    with (evaluation / "hub182_cases.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    modes = ["native", "autonomous", "reactive"]
    scenes = defaultdict(dict)
    counts = Counter()
    for name in sorted({r["volume"] for r in rows}):
        with ZipFile(evaluation / name) as archive:
            for r in (item for item in rows if item["volume"] == name):
                data = json.loads(archive.read(r["folder"] + "result.json"))
                key = r["task"], int(r["seed"])
                if key != (data["task"], int(data["seed"])) or r["mode"] in scenes[key]:
                    raise ValueError(key)
                if int(r["success"]) != int(data["success"]) or int(r["steps"]) != data["steps"]:
                    raise ValueError(key)
                if archive.getinfo(r["folder"] + "review.mp4").file_size <= 0:
                    raise ValueError(key)
                scenes[key][r["mode"]] = bool(data["success"])
                counts[key[0]] += 1
    if len(counts) != 5 or set(counts.values()) != {144} or len(scenes) != 240:
        raise ValueError("Incomplete panel")
    if any(set(v) != set(modes) for v in scenes.values()):
        raise ValueError("Missing paired condition")
    total = [sum(v[m] for v in scenes.values()) for m in modes]
    rescued = sum(not v["autonomous"] and v["reactive"] for v in scenes.values())
    lost = sum(v["autonomous"] and not v["reactive"] for v in scenes.values())
    with ZipFile(evaluation / "follow.zip") as archive:
        follow = json.loads(archive.read("done.json"))
    stats = dict(files=checked, episodes=len(rows), steps=sum(int(r["steps"]) for r in rows),
                 rgb_times=sum(int(r["rgb_times"]) for r in rows), solved=dict(zip(modes, total)),
                 rescued=rescued, lost=lost, groups=follow["groups"], outputs=follow["outputs"])
    if (total, rescued, lost, stats["groups"], stats["outputs"]) != ([166, 204, 213], 9, 0, 778, 3215):
        raise ValueError(stats)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.evaluation, args.model), indent=2))
