"""Use live poses and reuse rigid local geometry in the native bottle-in-bin test."""
import json
import os
from time import perf_counter

import numpy as np


def static_box_reader(layout):
    """Rigid bounding vertices are stored in object coordinates and are fixed until reset."""
    boxes = {}
    def read_box(inst_name, env_idx):
        key = env_idx, inst_name
        if key in boxes:
            return boxes[key]
        kind = layout.instance_type_by_env[env_idx].get(inst_name)
        if kind and kind.lower() in ("rigid", "geometry"):
            records = layout.object_records_by_type[kind.capitalize()].metadata_by_env[env_idx]
            vertices = (records.get(inst_name) or {}).get("geometry", {}).get("oriented_bbox", {}).get("vertices")
            if vertices is not None:
                boxes[key] = np.asarray(vertices, dtype=float).reshape(-1, 3)
                return boxes[key]
        return layout.get_instance_bbox_vertices(inst_name=inst_name, env_idx=env_idx)
    return read_box


def reuse_bottom(parser, args, project, read_box=None):
    layout = parser.layout_manager
    if read_box is None:
        read_box = layout.get_instance_bbox_vertices
    index = args["env_idx"]
    names = [layout.get_instance_name(label=args[key], env_idx=index) for key in ("label_A", "label_B")]
    if any(name is None for name in names):
        return 0.0
    shapes = []
    for name in names:
        pos, rot = layout.get_instance_pose(inst_name=name, env_idx=index)
        box = read_box(inst_name=name, env_idx=index)
        if pos is None or rot is None or box is None:
            return 0.0
        pose = np.concatenate((np.asarray(pos, dtype=float).reshape(-1)[:3],
                               np.asarray(rot, dtype=float).reshape(-1)[:4]))
        shapes.append(project(origin_pose=pose, origin_bbox_points=np.asarray(box, dtype=float).reshape(-1, 3)))
    (bottle, lower, upper), (bin_outline, floor, rim) = shapes
    return float(args.get("min_z_gap", 0.) <= lower - floor <= args["max_z_gap"]
                 and bin_outline.contains(bottle) and upper < rim and lower > floor - 0.03)


def configure(loop):
    """Original is authoritative on the baseline; subsequent training opts in after the paired check."""
    from pathlib import Path
    from utils.transformer import calc_polygon
    parser = loop.env.reward_manager.func_parser
    original = type(parser).is_A_on_B_bottom.__get__(parser)
    root = loop.output.parent
    rollback = root / "geometry-use-original"
    mode = "original"
    cfg = loop.cfg
    aligned_eval = loop.mode == "eval" and cfg.get("eval_renderer") == "chunk"
    paired = loop.mode == "eval" and not aligned_eval and not (loop.output / "geometry-baseline.json").exists() and not rollback.exists()
    trial_wave = None
    if not paired and cfg["bottle_geometry"] == "trial_reuse" and not rollback.exists():
        passed = []
        for gpu in (5, 6):
            receipt = root / f"native-g{gpu}" / "geometry-baseline.json"
            if receipt.exists():
                sample = json.loads(receipt.read_text())
                passed.append(sample["pairs"] > 0 and sample["mismatches"] == 0 and sample["positive"] > 0)
        if len(passed) == 2 and all(passed):
            mode = "reuse"
            if loop.mode == "train" and not (loop.output / "geometry-train-2.json").is_file():
                trial_wave = 2 if (loop.output / "geometry-train-1.json").is_file() else 1
                optimized = (cfg["gpu"] == 6) == (trial_wave == 1)
                mode = "reuse" if optimized else "original"
    cache_shapes = ((loop.mode == "train" or aligned_eval) and mode == "reuse" and trial_wave is None
                    and cfg.get("cache_static_bottle_boxes", False)
                    and not (root / "geometry-no-static-cache").exists())
    read_box = static_box_reader(parser.layout_manager) if cache_shapes else None
    def fast(args):
        return reuse_bottom(parser, args, calc_polygon, read_box)
    data = dict(mode="paired_original" if paired else mode, static_box_cache=cache_shapes, pairs=0, positive=0, mismatches=0,
                measured_original_seconds=0., measured_reuse_seconds=0.)
    if trial_wave is not None:
        data.update(trial_wave=trial_wave, predicate_calls=0, predicate_seconds=0.)
    if paired:
        calls = 0
        def check(args):
            nonlocal calls
            calls += 1
            if calls % 47:
                return original(args)
            # Alternate which implementation reads the live state first.
            times = {}
            values = {}
            functions = (("original", original), ("reuse", fast))
            for key, fn in (functions if data["pairs"] % 2 else reversed(functions)):
                tick = perf_counter()
                values[key] = fn(args)
                times[key] = perf_counter() - tick
            data["pairs"] += 1
            data["positive"] += int(bool(values["original"]))
            data["measured_original_seconds"] += times["original"]
            data["measured_reuse_seconds"] += times["reuse"]
            if values["reuse"] != values["original"]:
                data["mismatches"] += 1
                if not rollback.exists():
                    rollback.write_text("Different decisions in the paired native comparison\n")
            return values["original"]
        parser.is_A_on_B_bottom = check
    elif trial_wave is not None:
        selected = fast if mode == "reuse" else original
        def timed(args):
            start = perf_counter()
            value = selected(args)
            data["predicate_calls"] += 1
            data["predicate_seconds"] += perf_counter() - start
            return value
        parser.is_A_on_B_bottom = timed
    else:
        parser.is_A_on_B_bottom = fast if mode == "reuse" else original
    loop.geometry_receipt = data


def finish_wave(loop):
    data = loop.geometry_receipt
    if data["mode"] == "paired_original" or "trial_wave" in data:
        name = "geometry-baseline.json" if data["mode"] == "paired_original" else f"geometry-train-{data['trial_wave']}.json"
        dest = loop.output / name
        tmp = dest.with_suffix(".pending")
        tmp.write_text(json.dumps(data))
        os.replace(tmp, dest)
