"""Validate and select native host-RAM checkpoint staging before starting a production continuation."""
import json
import subprocess
import sys
import time
from pathlib import Path

from omegaconf import OmegaConf


def configure_checkpoint_writer(config, output, env, runtime, experiment_root):
    config.actor.size_async_checkpoint = False
    checks = experiment_root / "checks"
    tiered = checks / f"{output.name}-tiered-checkpoint.json"
    config.actor.size_tiered_checkpoint = None
    if tiered.is_file() and json.loads(tiered.read_bytes()).get("enabled"):
        from size_tiered_checkpoint import configure, repair
        selected = json.loads(tiered.read_bytes())
        mode = selected.get("mode", "trial")
        if mode not in ("trial", "enabled"):
            raise ValueError("Tiered checkpoint mode must be trial or enabled")
        hot = Path(selected.get("hot", f"/data/chenyiteng/models/size-ranking-1207/{output.name}"))
        report = checks / f"{output.name}-tiered-checkpoint-result.json"
        storage = configure(hot, output, archive_every=selected.get("archive_every", 1000),
                            reserve_bytes=selected.get("reserve_bytes", 2 * 1024**3))
        repair(storage)
        previous = json.loads(report.read_bytes()) if report.is_file() else {}
        if mode == "enabled" or not previous.get("saved"):
            config.actor.size_tiered_checkpoint = dict(hot=str(hot), mode=mode, report=str(report),
                                                       trial_step_multiple=storage["archive_every"])
        return  # Do not run the previously slower RAM-staging trial on this route.
    decision = checks / "action-expert-host-checkpoint.json"
    if not decision.is_file():
        markers = (output / "checkpoints").glob("global_step_*/size_complete.json")
        source = max((m.parent for m in markers), key=lambda p:int(p.name[12:]), default=None)
        if source is None:
            return
        dest = checks / f"host-checkpoint-{time.time_ns()}"
        (dest / "scratch").mkdir(parents=True)
        trial = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
        trial.runner.resume_dir = str(source)
        trial.runner.logger.log_path = str(dest)
        trial.runner.logger.experiment_name = "scratch"
        trial.actor.group_name = "SizeHostCheckpointTrial"
        trial.actor.size_async_checkpoint = True
        trial.actor.size_checkpoint_trial = str(dest)
        OmegaConf.save(trial, dest / "size_ranking.yaml")
        driver = Path(__file__).with_name("acceptance_driver.py")
        argv = [sys.executable,"-uB",str(driver),"--config-dir",str(dest),"--config-name","size_ranking",
                "--runtime",str(runtime),"--receipt-dir",str(dest),"--namespace","VisualSteeringSftSizeCheckpoint"]
        with (dest / "trial.log").open("w") as log:
            run = subprocess.run(argv, env=env, stdout=log, stderr=subprocess.STDOUT)
        verified = dest / "verified.json"
        if run.returncode or not verified.is_file():
            print(f"Continuing with native synchronous checkpoints; trial output in {dest}",flush=True)
            return
        receipt = json.loads(verified.read_bytes())
        pending = decision.with_suffix(".pending")
        pending.write_text(json.dumps(receipt,indent=2))
        pending.replace(decision)
    from size_checkpoint_timing import refresh_decision
    report = refresh_decision(decision, output, int(config.runner.save_interval))
    config.actor.size_async_checkpoint = bool(report["applied"])
