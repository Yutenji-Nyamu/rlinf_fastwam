"""Cold-start comparison. Fixed policy shape, original simulator, seeds, triggers and actions."""
import hashlib
import json
import sys
from pathlib import Path

import size_experiment_queue as q
import cabinet_stages as cs
import cabinet_recenter_experiment as center
import cabinet_regrasp_experiment as grab
from cabinet_experiment import BANK, JOB, read, save
from cabinet_policy73 import WIDTH

ROOT = cs.ROOT / "controlled-73"
START = q.start_service
REF = "regrasp-46500"
TASK = "task-50000"
CONTROL = "replan"
ORDER = [REF, "recenter-30000", "recenter-35500", "recenter-39000", "recenter-44500",
         CONTROL, "recenter-45000", "recenter-50000", TASK, "regrasp-27000", "regrasp-31000",
         "regrasp-35000", "regrasp-39000", "regrasp-45000", "regrasp-50000"]


def key(name):
    return "cabinet-fixed73-" + name + q.CABINET_PROTOCOL


def output(name):
    return q.EVALUATION / key(name) / "formal/A"


def make_plan():
    import torch
    tbl = read(cs.FAST / "regrasp50k-best/size_slots.json")["tables"]
    task = Path(tbl["task"]["checkpoint"])
    assert task.name == "global_step_50000" and tbl["regrasp"]["checkpoint"].endswith("/global_step_46500")
    frozen = torch.load(task / "size_prompt.pt", map_location="cpu", weights_only=True)
    rows = []
    for name in ORDER:
        mode, step = ("recenter", 44500) if name == CONTROL else name.split("-")
        job = JOB if mode == "task" else cs.FAST / ("slot2-" + mode + "-256-adamw")
        candidates = read(job / "selected-by-loss.json")["candidates"]
        selection = next(row for row in candidates if row["step"] == int(step))
        path = Path(selection["checkpoint"])
        assert path.resolve().is_relative_to(Path("/data")) and read(path / "size_complete.json")["step"] == int(step)
        data = torch.load(path / "size_prompt.pt", map_location="cpu", weights_only=True)
        assert all(torch.equal(frozen["task"][k], data["task"][k]) for k in ("vision", "action"))
        weight = path
        if mode != "task":
            assert data["order"] == ["guide", "task"]
            weight = cs.FAST / ("fixed73-" + name)
            tables = dict(tbl)
            tables[mode] = dict(checkpoint=str(path), table="guide")
            spec = dict(base_model=str(q.BASE), tables=tables, scheduler=f"cabinet-{mode}-v1")
            if name == CONTROL:
                spec["ablation"] = "recenter trigger, policy uses task only"
            target = weight / "size_slots.json"
            if target.exists():
                assert read(target) == spec
            else:
                save(target, spec)
        rows.append(dict(name=name, weight=str(weight), checkpoint=str(path),
                         loss500=None if name == CONTROL else selection["mean_loss_500"],
                         sha256=hashlib.sha256((path / "size_prompt.pt").read_bytes()).hexdigest()))
    cohort = read(BANK)
    assert len(set(cohort["seeds"])) == 192 and len(rows) == len(set(ORDER))
    return dict(rows=rows, protocol=cohort["sha256"], width=WIDTH, seeds=192, cards=list(q.CARDS))


def launch(stack, cmd, port, log):
    assert cmd[3] == "policy" and Path(cmd[1]).name == "size_runtime.py"
    mode = "replan" if Path(log).parent == output(CONTROL) else "normal"
    cmd[1] = str(Path(__file__).with_name("cabinet_policy73.py"))
    cmd.insert(4, mode)
    cmd[cmd.index("--max-batch") + 1] = str(WIDTH)
    return START(stack, cmd, port, log)


def audit(name, weight, bank, summary):
    root = output(name)
    calls = {}
    for log in root.glob("batches-g*.jsonl"):
        for line in log.read_bytes().splitlines():
            for req in json.loads(line)["requests"]:
                assert req["numerical_width"] == WIDTH
                calls[req["seed"], req["noise_seed"]] = req
    rows = {}
    for seed in bank["seeds"]:
        case = root / f"seed-{seed}"
        result = read(case / "result.json")
        if name != TASK:
            replay = grab.replay if name.startswith("regrasp") else center.replay
            replay(seed, root, weight, bank)
        trace = []
        for line in (case / "chunks.jsonl").read_bytes().splitlines():
            c = json.loads(line)
            req = calls[seed, c["noise_seed"]]
            route = c.get("route", ["task"])
            expected = ["task"] if name == CONTROL and route[0] == "recenter" else route
            assert req.get("prompt_route", ["task"]) == expected
            trace.append([c["start"], route[0], expected[0]])
        rows[str(seed)] = dict(win=bool(result["native_success"]), trace=trace)
    wins = sorted(int(s) for s, v in rows.items() if v["win"])
    assert len(rows) == summary["n"] == 192 and len(wins) == summary["success"]
    return dict(name=name, wins=wins, cases=rows)


def compare(rows):
    result = {}
    for name, data in rows.items():
        baseline, signal = (TASK, "regrasp") if name.startswith("regrasp") else (REF, "recenter")
        if name == TASK:
            baseline, signal = TASK, "none"
        used = [int(s) for s, row in data["cases"].items() if any(t[1] == signal for t in row["trace"])]
        w = set(data["wins"])
        item = dict(success=len(w), triggered=used, triggered_success=len(w.intersection(used)))
        for base in dict.fromkeys([baseline] + ([CONTROL] if name.startswith("recenter") else [])):
            if base not in rows:
                continue
            before = set(rows[base]["wins"])
            item[base] = dict(gained=sorted(w - before), lost=sorted(before - w),
                              changed_without_trigger=sorted((w ^ before) - set(used)))
        result[name] = item
    return result


def main():
    plan = make_plan()
    if "--prepare" in sys.argv:
        print(json.dumps(plan))
        return
    assert plan == read(ROOT / "request.json")
    bank = read(BANK)
    q.start_service = launch
    rows = {}
    for i, spec in enumerate(plan["rows"], 1):
        name, weight = spec["name"], Path(spec["weight"])
        save(ROOT / "progress.json", dict(number=i, name=name, total=len(ORDER), done=list(rows)))
        receipt = ROOT / (name + ".json")
        if not receipt.exists():
            if name == TASK:
                cs.evaluate(bank, "cabinet-fixed73-" + name, weight)
            else:
                q.evaluate(key(name), weight, "A", "formal")
            summary = read(output(name) / "summary.json")
            assert summary["language_protocol"] == bank["sha256"] and summary["checkpoint"] == str(weight)
            save(receipt, audit(name, weight, bank, summary))
        rows[name] = read(receipt)
        save(ROOT / "scores.json", compare(rows))
    save(ROOT / "complete.json", compare(rows))


if __name__ == "__main__":
    main()
