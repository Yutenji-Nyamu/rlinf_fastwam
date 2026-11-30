"""Prepare an isolated trial, or run it from the existing two-GPU handoff."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
from pathlib import Path
import shutil
import time
import traceback


MODES = ("velocity-on", "velocity-off")


def replace_one(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Existing A/B runner differs at {old}")
    return text.replace(old, new, 1)


def prepare(source, dest):
    if dest.exists():
        raise FileExistsError(f"Use a new trial directory: {dest}")
    entry = (source / "trial_entry.py").read_text()
    if "from physics_probe import install" in entry:
        entry = replace_one(entry, "from physics_probe import install", "from velocity_probe import install")
    else:
        anchor = "            instrument(loop)"
        entry = replace_one(entry, anchor, anchor + "\n            from velocity_probe import install\n            install(loop)")
    policy = (source / "policy_ab.py").read_text()
    anchor = "            executed=proposed.copy()"
    capture = """
            if i in (1, 3):
                np.savez(box/f"velocity-input-{i}.npz",
                         main=obs["main_images"][fixed], wrist=obs["wrist_images"][fixed],
                         state=obs["states"][fixed], actions=proposed[fixed], active=active[fixed])
"""
    policy = replace_one(policy, anchor, anchor + capture)
    for filename, text in (("trial_entry.py", entry), ("policy_ab.py", policy)):
        compile(text, filename, "exec")
    for g in (5, 6):
        if not (source / f"g{g}-base/worker/actions-0.npy").is_file():
            raise FileNotFoundError(f"GPU {g} paired action tape")
    dest.mkdir()
    (dest / "trial_entry.py").write_text(entry)
    (dest / "policy_ab.py").write_text(policy)
    for name in ("ab_runner.py", "ab_native.py", "report_ab.py", "native_shards.py"):
        shutil.copyfile(source / name, dest / name)
    for name in ("camera_probe.py", "camera_warmup.py"):
        if (source / name).exists():
            shutil.copyfile(source / name, dest / name)
    for name in ("velocity_probe.py", "velocity_pair.py"):
        shutil.copyfile(Path(__file__).with_name(name), dest / name)
    for g in (5, 6):
        (dest / f"g{g}-base").symlink_to((source / f"g{g}-base").resolve(), target_is_directory=True)


def run_job(root, full, plan):
    """Called instead of a new scheduler; full and plan come from the existing slot."""
    if sorted(card[0] for card in full) != [5, 6]:
        raise ValueError("This trial uses GPUs 5 and 6")
    spec = importlib.util.spec_from_file_location("velocity_ab_runner", root / "ab_runner.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)

    def per_card(card):
        for mode in MODES if card[0] == 5 else reversed(MODES):
            try:
                runner.run_one(card, root, Path(plan["training_source"]).parent, plan, mode)
            except Exception:
                (root / f"error-g{card[0]}-{mode}.txt").write_text(traceback.format_exc())
                raise

    runner.save(root / "started.json", {"time": time.time()})
    try:
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(per_card, full))
    finally:
        runner.save(root / "released.json", {"time": time.time()})


def summarize(root):
    # Run in the existing model env (NumPy). Reuse the existing source of timing/pose metrics.
    import sys
    import numpy as np
    sys.path.insert(0, str(root))
    from report_ab import pose_delta, describe, view
    out = {}
    for g in (5, 6):
        cases = [view(root, g, mode) for mode in MODES]
        if not all(cases):
            continue
        a, b = cases
        left, right = a[1], b[1]
        assert left["digests"] == right["digests"] and left["fixed"] == right["fixed"]
        fixed = set(left["fixed"])
        fixed_rows = [(left["rows"][i], right["rows"][i]) for i in sorted(fixed)]
        distance, angle = pose_delta(a[0], b[0], left, right["diffs"])
        frames = {}
        for query in (1, 3):
            with np.load(a[0] / f"worker/velocity-input-{query}.npz") as x, np.load(b[0] / f"worker/velocity-input-{query}.npz") as y:
                common = x["active"] & y["active"]
                def mae(key, cam=None):
                    dx = x[key][common].astype(np.int16) - y[key][common].astype(np.int16)
                    if cam is not None:
                        dx = dx[:, cam]
                    return float(np.abs(dx).mean())
                arm = (x["actions"][common] - y["actions"][common])[:, :, [0,1,2,3,4,5,7,8,9,10,11,12]]
                jaw = (x["actions"][common] - y["actions"][common])[:, :, [6,13]]
                if np.any(common):
                    frames[query] = dict(active_fixed=int(common.sum()),state_max=float(np.max(np.abs(x["state"][common]-y["state"][common]))),
                        rgb_mae=[mae("main"),mae("wrist",0),mae("wrist",1)],action_arm_rms_deg=float(np.rad2deg(np.sqrt(np.mean(arm**2)))),
                        jaw_mae=float(np.abs(jaw).mean()))
        runtime = []
        for case, _, _ in cases:
            receipts = [json.loads(f.read_bytes()) for f in sorted(case.glob("worker-eval-p*/velocity.json"))]
            if len(receipts) != 4 or not all({"before_first_action_substep","after_chunk_1"} <= r.keys() for r in receipts):
                raise ValueError(f"Incomplete effective settings on GPU {g}: {case.name}")
            runtime.append(receipts)
        out[g] = dict(modes=MODES,wall_s=[v[1]["wall_s"] for v in cases],action_s=[v[1]["act_s"] for v in cases],
                      native=[v[2] for v in cases],fixed_same=sum(x==y for x,y in fixed_rows),fixed_n=len(fixed_rows),
                      closed_success=[sum(r["success"] for i,r in enumerate(v[1]["rows"]) if i not in fixed) for v in cases],
                      pose_mm=describe(distance),pose_deg=describe(angle),frames=frames,settings=runtime)
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=["prepare", "results"])
    cli.add_argument("directory", type=Path)
    cli.add_argument("destination", type=Path, nargs="?")
    args = cli.parse_args()
    if args.action == "prepare":
        if not args.destination:
            cli.error("prepare requires source and destination")
        prepare(args.directory, args.destination)
    else:
        print(json.dumps(summarize(args.directory), ensure_ascii=False))
