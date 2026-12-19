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
    if folder.name == "guided126":
        assert stage == "guided"
        src = src.replace("from gar_speed_worker123 import GarSpeed123 as SizeWorker",
                          "from gar_guided_worker126 import Guided126 as SizeWorker")
        cls = "Guided126"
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
            limit = {"raw": 600, "guided": 510, "soft": 265}[stage]
            seconds = (610 if folder.name == "guided126" else 440 if folder.name == "prefix125" else 490 if folder.name == "catch125"
                       else limit if folder.name == "layers123" else 240)
            code = proc.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            proc.terminate()
            code = proc.wait(timeout=155)
    outcome = read(run / "outcome.json")
    assert outcome["cleanup_completed"]
    print(time.ctime(), stage, "result", code, flush=True)
    return dict(code=code, seconds=outcome["duration_seconds"])


def before_resume(early=False):
    """Run once at the requested save, or at the original fallback boundary."""
    folder = ROOT / "layers123"
    request = read(folder / "request.json")
    assert request == dict(stages=["raw", "guided", "soft"], layers=[6, 12, 15, 6], cards=[5, 6], raw_step=9500)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "5,6"
    if early:
        gate = read(ROOT / "speed125/request.json")
        assert gate["controller"] == os.getppid() and read(q.STATE / "queue.json")["stage"] == "gar_speed125"
        assert read(JOB / "checkpoints" / f"global_step_{gate['target']}/size_complete.json")["step"] == gate["target"]
        assert read(Path(gate["launch"]) / "outcome.json")["cleanup_completed"]
    else:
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


def finish125():
    """Use the same handoff, only when the earlier autonomous slot ran out of time."""
    switch = ROOT / "speed125"
    folder = switch / "catch125"
    first = ROOT / "layers123"
    request = read(switch / "request.json")
    if (os.getppid() != request["controller"] or request["target"] != 25500
            or read(switch / "resuming.json")["controller"] != os.getppid()
            or folder.exists() or not (switch / "probe-returned.json").is_file()):
        return
    status = read(q.STATE / "queue.json")
    progress = read(first / "progress.json")
    if (set(progress) != {"raw", "guided", "soft"} or progress["raw"]["code"] != 15
            or (first / "raw/batch64-rank-0.json").is_file()):
        return
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "5,6"
    if status.get("stage") != "cabinet_training" or status.get("resume") != 25500:
        return
    assert all(read(first / name / "outcome.json")["cleanup_completed"] for name in progress)
    assert read(JOB / "checkpoints/global_step_25500/size_complete.json")["step"] == 25500
    folder.mkdir()
    q.status("gar_layer_probe", cards=[5, 6], phase="raw", directory=str(folder))
    result = launch("raw", folder)
    save(folder / "progress.json", dict(raw=result))
    q.status("cabinet_training", phase="reopen113", resume=25500, cards=[5, 6], next="gar")


def main():
    if sys.argv[1:] == ["prefix"]:
        folder = ROOT / "prefix125"
        request = read(folder / "request.json")
        assert request["controller"] == os.getppid() and request["target"] == 26000
        assert read(q.STATE / "queue.json")["stage"] == "gar_speed125"
        assert read(Path(request["launch"]) / "outcome.json")["cleanup_completed"]
        assert read(JOB / "checkpoints/global_step_26000/size_complete.json")["step"] == 26000
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "5,6"
        assert not (folder / "raw").exists()
        q.status("gar_layer_probe", cards=[5, 6], directory=str(folder), phase="prefix")
        save(folder / "progress.json", {"raw": launch("raw", folder)})
        return
    if sys.argv[1:] == ["early"]:
        return before_resume(early=True)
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
