"""CPU contract test for the grid. No simulation, model calls, job changes or benchmark results."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import gar_matrix119 as grid
from gar_matrix119 import q, TASK
from gar_eval117 import WEIGHTS


def synthesize(label, model, condition, split):
    # Keep the real frozen instructions and noise mapping. Only simulate the runner's I/O.
    _, bank = q.cohort(split, label)
    budget = int(os.environ["GAR_BUDGET"])
    assert condition == "A" and split == "formal" and len(bank["seeds"]) == 192
    assert f"guided-k{budget}-" in label and os.environ["CABINET_BATCH_MODE"] == "fixed16"
    assert f"plan(observation, {budget})" in (q.OPS / "episode119.py").read_text()
    out = q.EVALUATION / label / split / condition
    out.mkdir(parents=True, exist_ok=True)
    goals = [dict(role=r, slot=t, offset=c, values=[0.] * n)
             for r,t,c,n in [("align", 18, 7, 6), ("grab_end", 35, 13, 1),
                             ("front", 4, 7, 6), ("grab_start", 21, 13, 1)]]
    with (out / "batches-g5.jsonl").open("w") as logs:
        for index, seed in enumerate(bank["seeds"]):
            folder = out / f"seed-{seed}"
            q.save(folder / "initial.json", dict(checkpoint=str(model), task=TASK, horizon=50,
                                                denoising_steps=10, limit=700))
            instruction = bank["by_seed"][str(seed)]["text"]
            q.save(folder / "result.json", dict(seed=seed, goal=instruction, condition="A",
                                                language_protocol=bank["sha256"], native_success=index != budget,
                                                calls=1, steps=29))
            noise = int.from_bytes(hashlib.sha256(f"{TASK}:{seed}:1".encode()).digest()[:8],"big") % (2**63-1)
            count = min(budget, index % 5)
            plan = dict(budget=budget, available=index%5, phase="open", goals=goals[:count])
            receipt = dict(budget=budget, count=count, cells=sum(len(g["values"]) for g in goals[:count]),
                           steps=10, known_max_abs=0.)
            req = dict(seed=seed, call=1, numerical_width=16, task=TASK, noise_seed=noise, gar=plan, gar_audit=receipt)
            logs.write(json.dumps(dict(requests=[req]))+"\n")
            chunk = dict(start=0, end=29, instruction=instruction, noise_seed=noise, guidance=None,
                         gar=plan, gar_audit=receipt)
            (folder / "chunks.jsonl").write_text(json.dumps(chunk)+"\n")
    return dict(checkpoint=str(model), n=192, language_protocol=bank["sha256"], success=191,
                callbacks=0, interventions=0, agent_errors=0)


def test():
    original = q.OPS, q.OUT, q.EVALUATION
    with tempfile.TemporaryDirectory(prefix="gar119-contract-") as tmp:
        root = Path(tmp).resolve()
        out = root / "guided-selection"
        ckpts = [root / f"global_step_{s}" for s in (50000, 34000, 45000)]
        for p in ckpts:
            q.save(p / "size_policy.json", dict(step=int(p.name[12:]), update_scope="action_expert",
                                                kind="full", base_model=str(q.BASE), gar_guided=True))
            (p / WEIGHTS).parent.mkdir(parents=True)
            (p / WEIGHTS).write_bytes(b"fixture")
        with patch.object(q, "evaluate", side_effect=synthesize) as runner:
            grid.select(out, ckpts)
            assert runner.call_count == 15
        assert (q.OPS, q.OUT, q.EVALUATION) == original
        specs = q.read(out / "candidates.json")
        assert len({s["label"] for s in specs}) == 15
        matrix = q.read(out / "matrix.json")
        assert matrix["total_episodes"] == 2880
        for r in matrix["rows"]:
            assert [len(s) for s in r["gained"]] == [0,1,1,1,1]
        assert q.read(out / "selected.json")["budget"] == 0
        last = q.read(out / (specs[-1]["label"]+".json"))
        assert last["actual_counts"] == [39,39,38,38,38] and last["past_terminal"] == 114
        # A different budget cannot be silently reclassified as this run.
        bank = q.cohort("formal", last["label"])[1]
        try:
            grid.audit_guidance(Path(last["results"]), bank, 3, 192)
        except ValueError:
            pass
        else:
            raise AssertionError("Mixed-up budget accepted")
        print("synthetic only: 3 checkpoints x 5 caps x 192 scenes, corrupted cap rejected")


if __name__ == "__main__":
    test()
