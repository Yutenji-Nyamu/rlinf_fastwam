"""Two full joint sweeps after extend93. Keep the original queue process and evaluation protocol."""
import os
import subprocess
import sys
import time
from pathlib import Path

ROWS = {"mix108a": (36000, 40000, 40000), "mix108b": (36000, 40000, 34500)}
PHASES = ("placement75", "retry75", "prevent75")
ANCHOR = '    if (root/"iteration75/complete.json").is_file() and (TRIAL/"accel79/paired92/request.json").is_file():'
HOOK = '''    if (root/"iteration75/mix108/request.json").is_file():
        from cabinet_mix108 import after_joint
        after_joint(q, root)
'''


def hook(code):
    assert code.count(ANCHOR) == 1
    return code if HOOK + ANCHOR in code else code.replace(ANCHOR, HOOK + ANCHOR)


def after_joint(q, root):
    dest = root / "iteration75/mix108"
    if (dest / "complete.json").exists() or not (dest.parent / "extend93/complete.json").is_file():
        return
    if q.read(dest / "request.json")["owner"] != os.getpid():
        return
    with (dest / "run.log").open("ab") as log:
        rc = subprocess.run([q.PY, "-uB", str(Path(__file__).resolve()), "run"],
                            cwd=q.B, stdout=log, stderr=subprocess.STDOUT).returncode
    q.save(dest / "returned.json", dict(code=rc, time=time.time()))


def evaluate(run):
    import cabinet_iteration75 as c
    from size_runtime import environment
    q = c.q
    dest = c.ROOT / "mix108"
    assert tuple(q.CARDS) == (5, 6) and tuple(c.STEPS) == PHASES
    for card in q.CARDS:
        env = environment(card)
        assert int(env["CUDA_VISIBLE_DEVICES"]) == c.read(Path(env["RLINF_OPENDW_GPU_SCOPE_MANIFEST"]))["physical_gpu"] == card
    assert len(c.read(c.BANK)["seeds"]) == 192
    assert c.panel.WIDTH == 16
    task = c.read(c.cs.FAST / "regrasp50k-best/size_slots.json")["tables"]["task"]["checkpoint"]
    assert task == c.read(c.cs.ROOT / "slot1-selected.json")["parents"]["task"] and task.endswith("/global_step_50000")
    if run:
        req = c.read(dest / "request.json")
        assert req["rows"] == {role: list(row) for role, row in ROWS.items()}
        assert set(c.read(dest.parent / "extend93/complete.json")["joint"]) == {"early","best","final"}
    q.start_service = c.panel.launch
    reports = {}
    for role, steps in ROWS.items():
        joint = {p: c.cs.FAST / f"slot2-{p}-256-adamw/checkpoints/global_step_{n}"
                 for p, n in zip(PHASES, steps)}
        for n, path in zip(steps, joint.values()):
            assert (path / "size_prompt.pt").is_file() and c.read(path / "size_complete.json")["step"] == n
        print(role, steps, q.CARDS, c.panel.WIDTH, flush=True)
        if run:
            reports[role] = c.test("placement75", role, joint["placement75"], report_root=dest, joint=joint)
            c.save(dest / "progress.json", reports)
    if run:
        c.save(dest / "complete.json", reports)


if __name__ == "__main__":
    assert sys.argv[1] in ("check", "run")
    evaluate(sys.argv[1] == "run")
