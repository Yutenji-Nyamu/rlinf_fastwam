"""Replay causal RGB monitors on saved first attempts; no GPU, agent or simulator."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "inference"))
from block_progress_monitor import monitor, prime_target


def read(path):
    return json.loads(path.read_text())


def image(path):
    with Image.open(path) as frame:
        return np.asarray(frame.convert("RGB"))


def agent_tool_counts(policy):
    counts = Counter()
    for stream in policy.glob("*stream.jsonl"):
        with stream.open() as lines:
            for line in lines:
                event = json.loads(line)
                item = event.get("payload", {}).get("item", {})
                if event.get("method") == "item/completed" and item.get("type") == "mcpToolCall":
                    counts[item["tool"]] += 1
    return dict(counts)


def replay(case, record):
    policy = case / "policy"
    chunks = sorted(policy.glob("chunk-*-after-head.png"))
    if not (policy / "initial-head.png").exists() or not chunks:
        return None
    memory = {}
    first = read(chunks[0].with_name(chunks[0].name.replace("-after-head.png", ".json")))["request"]
    sources = [p["uv"] for p in (first.get("guidance") or {}).get("event_points", [])
               if p.get("kind") == "source" and p.get("uv") is not None]
    initial = image(policy / "initial-head.png")
    grounded = len(sources) == 1 and prime_target(initial, sources[0], memory)
    monitor({"head_rgb": initial, "memory": memory})
    alarms, wrong_detail = {}, None
    trace = []
    for png in chunks[:-1]:  # A native terminal / exhausted episode can no longer be interrupted.
        prefix = png.name.removesuffix("-after-head.png")
        step = read(policy / (prefix + "-after.json"))["episode_status"]["take_action_cnt"]
        command = read(policy / (prefix + ".json"))["request"].get("instruction")
        if command != first.get("instruction"):
            memory["first_settled"] = True
        out = monitor({"head_rgb": image(png), "memory": memory})
        if out["stable_intervals"] >= 1:
            alarms.setdefault("one_stable", step)
        if out["stable_intervals"] >= 3:
            alarms.setdefault("three_stable", step)
        if out["other_block_moved_first"]:
            alarms.setdefault("wrong_first", step)
            wrong_detail = [None if d is None else round(d, 2) for d in out["motion_in_block_widths"]]
        if out["trigger"]:
            alarms.setdefault("either", step)
        trace.append([step, out["stable_intervals"]])
    return dict(seed=int(case.name.split("-")[-1]), initial_success=record["status"] == "natural_success",
                initial_status=record["status"], actions=record.get("policy_actions"),
                grounded_first=bool(grounded), alarms=alarms, wrong_distance=wrong_detail,
                preterminal_frames=len(trace), stable_trace=trace)


def summary(rows):
    res = {}
    for group, success in (("initial_failure", False), ("natural_success", True)):
        pool = [r for r in rows if r["initial_success"] == success]
        matched = [r for r in pool if r["stable_trace"] and r["stable_trace"][-1][0] >= 300]
        res[group] = dict(n=len(pool), grounded_first=sum(r["grounded_first"] for r in pool),
                          alarms={k: sum(k in r["alarms"] for r in pool)
                                  for k in ("one_stable", "three_stable", "wrong_first", "either")},
                          eligible_300=len(matched),
                          either_by_300=sum(r["alarms"].get("either", 10**9) <= 300 for r in matched))
    return res


def case_sheet(rollouts, filename):
    cases = [(100062, [0, 50, 100, 150]), (100021, [0, 50, 100, 150]),
             (100045, [0, 50, 150, 250]), (100049, [300, 550, 850, 1100])]
    sheet = Image.new("RGB", (4 * 320, 4 * 264), (20, 30, 43))
    pen = ImageDraw.Draw(sheet)
    for row, (seed, steps) in enumerate(cases):
        policy = rollouts / "blocks_ranking_size" / f"seed-{seed}" / "policy"
        frames = {0: policy / "initial-head.png"}
        for path in policy.glob("chunk-*-after.json"):
            step = read(path)["episode_status"]["take_action_cnt"]
            frames[step] = path.with_name(path.stem + "-head.png")
        for col, step in enumerate(steps):
            x, y = col * 320, row * 264
            with Image.open(frames[step]) as frame:
                sheet.paste(frame.convert("RGB"), (x, y))
            pen.text((x + 8, y + 244), f"seed {seed}   |   action {step}", fill="white")
    sheet.save(filename, quality=87)


def first_command_sheet(rollouts, filename):
    """Sample by seed alone; only the first column overlays the logged source and target."""
    folder = rollouts / "blocks_ranking_size"
    cases = [case for case in sorted(folder.glob("seed-*")) if int(case.name.split("-")[-1]) % 4 == 1
             and read(case / "done.json")["status"] in {"natural_success", "natural_failure", "recovered"}]
    sheet = Image.new("RGB", (4 * 256, len(cases) * 215), (20, 30, 43))
    pen = ImageDraw.Draw(sheet)
    rows = []
    for row, case in enumerate(cases):
        policy = case / "policy"
        chunks = sorted(policy.glob("chunk-*-after-head.png"))
        q = read(policy / "chunk-000.json")["request"]
        points = (q.get("guidance") or {}).get("event_points", [])
        receipt = read(policy / "policy_inputs" / "call-000001.json")
        with np.load(policy / "policy_inputs" / "call-000001.npz") as packed:
            model_head = packed["main_images"][0]
        raw = image(policy / "initial-head.png")
        commands = [read(pol.with_name(pol.name.replace("-after-head.png", ".json")))["request"]["instruction"]
                    for pol in chunks[:3]]
        rows.append(dict(seed=case.name, first_instruction=q["instruction"], points=points,
                         effective_instruction_matches=receipt["effective_instruction"] == [q["instruction"]],
                         model_head_changed_pixels=int(np.any(model_head != raw, axis=2).sum()),
                         same_instruction_for_three_chunks=all(c == q["instruction"] for c in commands),
                         tools_completed=agent_tool_counts(policy)))
        for col, path in enumerate([policy / "initial-head.png"] + chunks[:3]):
            with Image.open(path) as source:
                frame = source.convert("RGB")
            if not col:
                draw = ImageDraw.Draw(frame)
                for point in points:
                    u, v = point["uv"]
                    color = "#ff00ff" if point["arm"] == "left" else "#00ffff"
                    if point["kind"] == "source":
                        draw.ellipse((u-5, v-5, u+5, v+5), outline="black", fill=color, width=2)
                    elif point["kind"] == "target":
                        for w, c in [(5, "black"), (2, color)]:
                            draw.line((u-7, v, u+7, v), fill=c, width=w)
                            draw.line((u, v-7, u, v+7), fill=c, width=w)
            step = 0 if not col else read(path.with_name(path.name.replace("-head.png", ".json")))["episode_status"]["take_action_cnt"]
            x, y = col * 256, row * 215
            sheet.paste(frame.resize((256,192), Image.Resampling.LANCZOS), (x, y))
            pen.text((x+6, y+196), f"{case.name}   |   action {step}", fill="white")
    sheet.save(filename, quality=88)
    filename.with_suffix(".json").write_text(json.dumps(rows, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rollouts", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--figure", type=Path)
    p.add_argument("--first-commands", type=Path)
    args = p.parse_args()
    tasks = {}
    for task in ("blocks_ranking_size", "blocks_ranking_rgb", "stack_blocks_three"):
        rows, skipped = [], Counter()
        for case in sorted((args.rollouts / task).glob("seed-*")):
            record = read(case / "done.json")
            if record["status"] not in {"natural_success", "natural_failure", "recovered"}:
                skipped[record["status"]] += 1
                continue
            data = replay(case, record)
            if data is None:
                skipped["missing_frames"] += 1
            else:
                rows.append(data)
        tasks[task] = dict(excluded=dict(skipped), all=summary(rows),
                           even=summary([r for r in rows if r["seed"] % 2 == 0]),
                           odd=summary([r for r in rows if r["seed"] % 2 == 1]), episodes=rows)
    result = dict(protocol="Unmarked causal RGB; original instruction and its source click; before terminal; fixed predicates for three tasks.", tasks=tasks)
    args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n")
    if args.figure:
        case_sheet(args.rollouts, args.figure)
    if args.first_commands:
        first_command_sheet(args.rollouts, args.first_commands)
    for task, table in tasks.items():
        print(task, json.dumps(table["all"]), table["excluded"], flush=True)


if __name__ == "__main__":
    main()
