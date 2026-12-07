"""Extract first-closing observations and blinded RGB sheets from recorded size sorting."""
import argparse
import json
from pathlib import Path
from collections import Counter

import numpy as np
from PIL import Image, ImageDraw


def read(path):
    return json.loads(path.read_text())


def extract(case):
    policy = case / "policy"
    chunks = sorted(policy.glob("chunk-*-after.json"))
    before = 0
    first = None
    frames = {}
    for chunk in chunks:
        stem = chunk.name.removesuffix("-after.json")
        command = read(policy / (stem + ".json"))["request"]
        after = int(read(chunk)["episode_status"]["take_action_cnt"])
        frames[after] = policy / (stem + "-after-head.png")
        if first is None:
            first = command
        before = after
    if first is None:
        return None
    points = [p for p in (first.get("guidance") or {}).get("event_points", []) if p["kind"] == "source"]
    native = policy / "native_steps" / "policy"
    row = dict(seed=int(case.name.removeprefix("seed-")), initial=read(case / "done.json")["status"],
               first_instruction=first["instruction"], sources=points, event=None)
    limit = min(before, 150)
    for t in range(limit):
        path = native / f"step-{t:06d}.npz"
        if not path.is_file():
            break
        with np.load(path, allow_pickle=False) as z:
            changes = [arm for arm in ("left", "right")
                       if float(z[arm + "_gripper"]) > .5 >= float(z["after_" + arm + "_gripper"])]
            if not changes:
                continue
            closures = {}
            for arm in changes:
                xyz = z["after_" + arm + "_tcp_pose"][:3]
                cam = z["head_extrinsic_cv"] @ np.r_[xyz, 1.]
                pixels = z["head_intrinsic_cv"] @ cam
                closures[arm] = (pixels[:2] / pixels[2]).tolist() if cam[2] > 0 else None
            boundary = next((step for step in frames if step >= t + 1), None)
            # An agent can issue another command before the first physical close.
            active = []
            for chunk in chunks:
                if read(chunk)["episode_status"]["take_action_cnt"] == boundary:
                    active = read(policy / chunk.name.replace("-after.json", ".json"))["request"]["instruction"]
                    break
            row["event"] = dict(action=t + 1, boundary=boundary, close_uv=closures,
                                same_command=active == first["instruction"])
        break
    # Unmarked RGBs only. The reviewer never sees the measured TCP or monitor result.
    targets = [0, 50, 100, 150]
    pictures = [policy / "initial-head.png"] + [
        frames[min(frames, key=lambda s: abs(s-k))] for k in targets[1:]
    ]
    return row, pictures


def depth_receipts(policy):
    receipts = []
    for stream in policy.glob("*stream.jsonl"):
        for line in stream.open():
            ev = json.loads(line)
            item = ev.get("payload", {}).get("item", {})
            if ev.get("method") != "item/completed" or item.get("tool") != "sample_world_xyz":
                continue
            args = item.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args)
            output = [x.get("text", "") for x in (item.get("result") or {}).get("content", []) if x.get("type") == "text"]
            data = {}
            for value in output:
                try:
                    data = json.loads(value)
                except ValueError:
                    continue
                if isinstance(data, dict) and ("samples" in data or "success" in data or "error" in data):
                    break
            receipts.append(dict(seed=policy.parent.name, args=args, result=data, rpc_error=item.get("error")))
    return receipts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rollouts", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    rows, samples, depths = [], [], []
    for case in sorted(args.rollouts.glob("seed-*")):
        done = read(case / "done.json")
        if done["status"] not in {"natural_success", "recovered", "natural_failure"}:
            continue
        item = extract(case)
        if item is None:
            continue
        row, images = item
        rows.append(row)
        samples.append((row["seed"], images))
        if row["seed"] % 4 == 1:
            depths.extend(depth_receipts(case / "policy"))
    (args.out / "observations.json").write_text(json.dumps(rows, indent=2))
    (args.out / "depth.json").write_text(json.dumps(depths, indent=2))
    for base in range(0, len(samples), 7):
        sample = samples[base:base+7]
        out = Image.new("RGB", (4*240, len(sample)*198), (25, 30, 35))
        draw = ImageDraw.Draw(out)
        for j, (seed, paths) in enumerate(sample):
            for i, path in enumerate(paths):
                with Image.open(path) as img:
                    out.paste(img.convert("RGB").resize((240, 180)), (i*240, j*198))
                draw.text((i*240+4, j*198+181), f"{seed}  |  {path.stem}", fill="white")
        out.save(args.out / f"blind-{base//7}.jpg", quality=88)
    print(len(rows), Counter("closure" if r["event"] else "no_event" for r in rows), "depth queries", len(depths))


if __name__ == "__main__":
    main()
