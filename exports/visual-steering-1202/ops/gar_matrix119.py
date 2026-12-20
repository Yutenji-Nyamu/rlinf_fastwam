"""Run the 3 x 5 GAR grid with the original 192 drawer resets and fixed-16 policy."""
import argparse
from collections import Counter
from contextlib import contextmanager
from functools import partial
import json
import math
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import size_experiment_queue as q
from gar_memory135 import live
from gar_eval117 import TASK, audit, candidate

OPS = q.OPS
GAR = q.B / "rlinf/docs/rpent_robotwin_pi05/visual_steering_20261202/gar"


def stage(dst, budget):
    """As in cabinet_train113: only the GAR child sees this episode entry point."""
    if budget not in range(5):
        raise ValueError(budget)
    source = (q.B / "inference/size_eval_episode.py").read_text()
    plan = f"""            if self.calls == 1:
                self.gar119 = Planner(self)
            goals = self.gar119.plan(observation, {budget})
            req["gar"] = json.loads(json.dumps(goals, default=plain, allow_nan=False))
            packed["_collection_request"]=req"""
    verify = """            receipt = result["gar_audit"]
            for target in req["gar"]["goals"]:
                offset, values = target["offset"], target["values"]
                actual = actions[target["slot"]-1, offset:offset+len(values)]
                if not np.allclose(actual, values, rtol=0, atol=1e-5):
                    raise ValueError("Decoded GAR target changed")
            before=observation["robot_state"]"""
    free_query = '''            free=int(subprocess.check_output(["nvidia-smi","-i",card,"--query-gpu=memory.free",
                     "--format=csv,noheader,nounits"],text=True).strip())'''
    for old, new, count in (
        (free_query, '            from gar_memory135 import live\n            free=live(card, "free", 8000)', 1),
        ("Path(__file__).resolve().parents[1]", f"Path({str(q.B)!r})", 2),
        ("\n            packed[\"_collection_request\"]=req", "\n" + plan, 1),
        ("\n            before=observation[\"robot_state\"]", "\n" + verify, 1),
        ("noise_seed=noise,batch=result[\"batch_id\"]", "gar=req['gar'],gar_audit=receipt,noise_seed=noise,batch=result[\"batch_id\"]", 1),
    ):
        if source.count(old) != count:
            raise ValueError(f"Check the current episode hook: {old!r}")
        source = source.replace(old, new)
    source = f"import sys\nsys.path[:0] = [{str(GAR)!r}, {str(OPS)!r}]\nfrom planner119 import Planner\n" + source
    runtime = (OPS / "size_runtime.py").read_text()
    hook = 'str(B/"inference/size_eval_episode.py")'
    if runtime.count(hook) != 1:
        raise ValueError("Check the current episode launcher")
    runtime = f"import sys\nsys.path.append({str(OPS)!r})\n" + runtime.replace(hook, repr(str(dst / "episode119.py")))
    for name, text in (("size_runtime.py", runtime), ("episode119.py", source)):
        compile(text, str(dst / name), "exec")
        (dst / name).write_text(text)


@contextmanager
def workers(budget, output):
    launch = q.start_service

    def start(stack, cmd, port, log):
        if cmd[3] != "policy" or Path(cmd[1]).name != "size_runtime.py":
            raise ValueError("Unexpected non-GAR service")
        cmd[1] = str(OPS / "gar_policy119.py")
        return launch(stack, cmd, port, log)

    with tempfile.TemporaryDirectory(dir=output, prefix=f"entry-k{budget}-") as tmp:
        stage(Path(tmp), budget)
        wave = partial(q.wave, memory_used=partial(live, field="used"))
        with patch.dict(os.environ, CABINET_BATCH_MODE="fixed16", GAR_BUDGET=str(budget)), \
                patch.object(q, "wave", wave), \
                patch.object(q, "OPS", Path(tmp)), patch.object(q, "start_service", start), \
                patch.object(q, "EVALUATION", output / "rollouts"), patch.object(q, "OUT", output.parent):
            yield


def grid(checkpoints, output):
    specs = []
    for path in checkpoints:
        if not q.read(path / "size_policy.json").get("gar_guided"):
            raise ValueError(f"Not a guided checkpoint: {path}")
        specs.extend(dict(candidate(path, output, f"guided-k{k}"), budget=k) for k in range(5))
    steps = [s["step"] for s in specs if s["budget"] == 0]
    if len(steps) != 3 or len(set(steps)) != 3 or steps[0] != 50000 or steps[-1] != 45000:
        raise ValueError(f"Expected 50k, distinct lowest loss and 45k. Got {steps}")
    return specs


def audit_guidance(folder, bank, budget, calls):
    # Compare the packed, served and actually consumed requests. Earlier attempts
    # may have left extra batch logs, so count completed traces only.
    sent = {}
    for f in folder.glob("batches-g*.jsonl"):
        for line in f.read_bytes().splitlines():
            for r in json.loads(line)["requests"]:
                sent.setdefault((r["seed"], r["call"], r["noise_seed"]), []).append((r["gar"], r["gar_audit"]))
    counts, roles, slots = Counter(), Counter(), Counter()
    error, cut = 0., 0
    for seed in bank["seeds"]:
        case = folder / f"seed-{seed}"
        length = q.read(case / "result.json")["steps"]
        end = 0
        for index, line in enumerate((case / "chunks.jsonl").read_bytes().splitlines(), 1):
            row = json.loads(line)
            plan, receipt = row["gar"], row["gar_audit"]
            goals = plan["goals"]
            expected = sum(len(g["values"]) for g in goals)
            diff = receipt["known_max_abs"]
            if ((plan, receipt) not in sent.get((seed, index, row["noise_seed"]), [])
                    or plan["budget"] != budget or len(goals) != min(plan["available"], budget)
                    or [receipt[k] for k in ("budget", "count", "cells", "steps")] != [budget, len(goals), expected, 10]
                    or not math.isfinite(diff) or not 0 <= diff <= 1e-5
                    or row["start"] != end or row["end"] != min(end + 50, length)):
                raise ValueError(f"Invalid GAR trace for seed {seed} call {index}")
            counts[len(goals)] += 1
            error = max(error, diff)
            for goal in goals:
                roles[goal["role"]] += 1
                slots[goal["slot"]] += 1
                cut += int(goal["slot"] > row["end"] - end)
            end = row["end"]
        if end != length:
            raise ValueError(f"Incomplete execution for seed {seed}")
    if calls != sum(counts.values()) or (budget and not roles):
        raise ValueError("Missing GAR guidance or calls")
    return dict(actual_counts=[counts[i] for i in range(5)], by_role=dict(roles),
                slot_counts=[slots[i] for i in range(1, 51)], past_terminal=cut, max_error=error)


def summarize(reports):
    if len(reports) != 15:
        raise ValueError("All fifteen full runs are required")
    table = []
    for i in range(0, 15, 5):
        group = reports[i:i+5]
        base = group[0]
        if [r["budget"] for r in group] != list(range(5)) or any(
                r["checkpoint"] != base["checkpoint"] or r["n"] != 192 for r in group):
            raise ValueError("Unpaired checkpoint or scene set")
        failed = set(base["failed"])
        table.append(dict(step=base["step"], checkpoint=base["checkpoint"],
                          success=[r["success"] for r in group],
                          gained=[sorted(failed - set(r["failed"])) for r in group],
                          lost=[sorted(set(r["failed"]) - failed) for r in group]))
    return dict(rows=table, budgets=list(range(5)), scenes_per_run=192, total_episodes=15 * 192)


def select(output, checkpoints):
    output = output.resolve()
    specs = grid(checkpoints, output)
    _, bank = q.cohort("formal", specs[0]["label"])
    if len(bank["seeds"]) != 192 or bank["task"] != TASK or q.CARDS != (5, 6):
        raise ValueError("Expected the same 192 drawer scenes and two cards")
    manifest = output / "candidates.json"
    if manifest.exists() and q.read(manifest) != specs:
        raise ValueError(f"Different selection already in {output}")
    q.save(manifest, specs)
    reports = []
    for spec in specs:
        k, label = spec["budget"], spec["label"]
        with workers(k, output):
            stats = q.evaluate(label, Path(spec["checkpoint"]), "A", "formal")
            folder = q.EVALUATION / label / "formal/A"
            checks = audit(folder, bank, stats)
            info = audit_guidance(folder, bank, k, checks["calls"])
        report = {**spec, **stats, **checks, **info}
        q.save(output / f"{label}.json", report)
        reports.append(report)
        print(spec["step"], "budget", k, report["success"], "/192", info["actual_counts"], flush=True)
    matrix = summarize(reports)
    # Preserve the original autonomous selection solely for the independent offline probe.
    best = max(reports[::5], key=lambda r: r["success"])
    q.save(output / "matrix.json", matrix)
    q.save(output / "selected.json", best)
    return best


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["select"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("checkpoints", nargs=3, type=Path)
    args = parser.parse_args()
    try:
        from gar_scene135 import preflight
        preflight(args.output)
    except Exception as exc:
        print("Optional reset probe skipped", repr(exc), flush=True)
    select(args.output, args.checkpoints)
