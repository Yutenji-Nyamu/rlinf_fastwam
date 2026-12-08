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
