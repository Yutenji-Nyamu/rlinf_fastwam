"""Two GPU lanes, same layout IDs; repeat the official reset to measure simulator variability."""
from concurrent.futures import ThreadPoolExecutor
import importlib.util
from pathlib import Path
import sys
import time
import traceback

def run_job(root, full, plan):
    assert sorted(spec[0] for spec in full)==[5,6]
    spec=importlib.util.spec_from_file_location("settling_ab_runner",root/"ab_runner.py")
    runner=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    formal=Path(plan["training_source"]).parent
    runner.save(root/"started.json",dict(time=time.time(),step=runner.read(root/"ready.json")["step"]))
    def run_card(card):
        gpu=card[0]
        order=("base","short150","zero","repeat") if gpu==5 else ("base","repeat","zero","short150")
        for mode in order:
            try:
                if not (root/f"g{gpu}-{mode}"/"worker/result.json").is_file():
                    runner.run_one(card,root,formal,plan,mode)
            except Exception:
                (root/f"error-g{gpu}-{mode}.txt").write_text(traceback.format_exc())
                if mode=="base":break
    try:
        with ThreadPoolExecutor(2) as pool:list(pool.map(run_card,full))
    finally:
        runner.save(root/"released.json",dict(time=time.time()))
