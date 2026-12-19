"""Disposable speed experiment, using the existing two-GPU acceptance driver."""
import os
from pathlib import Path
import subprocess
import sys
import time
from omegaconf import OmegaConf

from gar_priority117 import JOB, read, save
from gar_train117 import ENV, ROOT, TR, B, build, entry, q

OUT = ROOT / "speed123"
CASES = ("raw", "guided", "soft")


def config(stage, folder):
    if stage == "soft":
        cfg = OmegaConf.load(max(JOB.glob("launches/*/size_ranking.yaml")))
        assert cfg.actor.size_slot2_attention_mode.endswith("/fwd,gpu12")
        assert cfg.actor.prompt_length == 256 and cfg.actor.size_defer_loss_read is False
    else:
        ckpt = Path(read(ROOT / "returned.json")["resume"])
        assert read(ckpt / "size_complete.json")["step"] == 9500
        _, cfg, _ = build(stage, ckpt if stage == "guided" else None)
    assert cfg.actor.global_batch_size == 32 and cfg.actor.micro_batch_size == 16
    assert cfg.cluster.component_placement.actor.placement == "5,6"
    cfg.runner.logger.log_path = str(folder)
    cfg.runner.logger.experiment_name = stage
    cfg.runner.resume_dir = None
    cfg.runner.max_steps = 64
    cfg.runner.save_interval = -1
    cfg.actor.group_name = "Speed123" + stage
    assert not cfg.actor.get("size_recompute") and not cfg.actor.get("size_checkpoint_trial")
    return cfg


def launch(stage, folder):
    run = folder / stage
    run.mkdir(parents=True)
    cfg = config(stage, folder)
    driver = entry(run)
    path = run / "size_entry.py"
    cls = "SoftSpeed123" if stage == "soft" else "GarSpeed123"
    src = path.read_text().replace("from gar_worker117 import GarWorker as SizeWorker",
                                  f"from gar_speed_worker123 import {cls} as SizeWorker")
    src = src.replace("runner.run()", "actor.measure123().wait()")
    assert cls in src and "actor.measure123().wait()" in src
    path.write_text(src)
    OmegaConf.save(cfg, run / "size_ranking.yaml")
    cmd = [q.PY, "-Bu", str(driver), "--config-dir", str(run), "--config-name", "size_ranking",
           "--runtime", str(B / "rlinf"), "--receipt-dir", str(run),
           "--namespace", "VisualSteeringSftSpeed123" + stage]
    print(time.ctime(), stage, "start", flush=True)
    with (run / "driver.log").open("xb") as out:
        proc = subprocess.Popen(cmd, cwd=B, env=ENV, stdin=subprocess.DEVNULL,
                                stdout=out, stderr=subprocess.STDOUT)
        try:
            limit = 480 if stage in ("raw", "guided") else 330
            code = proc.wait(timeout=limit if folder.name == 'layers123' else 240)
        except subprocess.TimeoutExpired:
            proc.terminate()
            code = proc.wait(timeout=155)
    outcome = read(run / "outcome.json")
    assert outcome["cleanup_completed"]
    print(time.ctime(), stage, "result", code, flush=True)
    return dict(code=code, seconds=outcome["duration_seconds"])


def before_resume():
    """Only between completed recovery evaluations and the first GAR restart."""
    folder = ROOT / "layers123"
    request = read(folder / "request.json")
    assert request == dict(stages=["raw", "guided", "soft"], layers=[6, 12, 15, 6], cards=[5, 6], raw_step=9500)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "5,6"
    assert (ROOT.parent / "iteration113/selected-joint.json").exists()
    assert not (ROOT / "finished.json").exists()
    assert max(int(f.parent.name[12:]) for f in (JOB.parent / "gar117-raw/checkpoints").glob(
        "global_step_*/size_complete.json")) == 9500
    with (folder / "started.json").open("x") as f:
        f.write(str(time.time()))
    results = {}
    for stage in request["stages"]:
        q.status("gar_layer_probe", cards=[5, 6], directory=str(folder), phase=stage)
        report = launch(stage, folder)
        results[stage] = report
        save(folder / "progress.json", results)
        if report["code"]:
            print("Trial failed and isolated namespace was drained", stage, flush=True)


def main():
    if sys.argv[1:] == ["check"]:
        from gar_speed_worker123 import GarSpeed123, SoftSpeed123
        for stage in CASES:
            cfg = config(stage, OUT)
            print(stage, cfg.actor.group_name, cfg.actor.size_retained_layers, cfg.runner.save_interval)
        return
    assert sys.argv[1:] == ["probe"] and os.environ["CUDA_VISIBLE_DEVICES"] == "5,6"
    request = read(OUT / "request.json")
    assert request["controller"] == os.getppid()
    assert read(q.STATE / "queue.json")["stage"] == "gar_speed123"
    results = {}
    for stage in CASES:
        results[stage] = launch(stage, OUT)
        save(OUT / "progress.json", results)
    assert all(v["code"] == 0 for v in results.values())


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Requires assertions")
    main()
