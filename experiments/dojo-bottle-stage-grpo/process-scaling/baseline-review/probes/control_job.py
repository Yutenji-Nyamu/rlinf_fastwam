"""Crossover on the existing 5/6 queue. Always release the formal owner when done."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import importlib.util
import time
import traceback

def run_job(root,full,plan):
    assert sorted(x[0] for x in full)==[5,6]
    spec=importlib.util.spec_from_file_location("control_pair_runner",root/"ab_runner.py")
    runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
    runner.save(root/"started.json",dict(time=time.time(),step=runner.read(root/"ready.json")["step"]))
    def per_card(card):
        modes=("control-off","control-on") if card[0]==5 else ("control-on","control-off")
        for mode in modes:
            try:
                runner.run_one(card,root,Path(plan["training_source"]).parent,plan,mode)
            except Exception:
                (root/f"error-g{card[0]}-{mode}.txt").write_text(traceback.format_exc())
                break
    try:
        with ThreadPoolExecutor(2) as pool:list(pool.map(per_card,full))
    finally:
        runner.save(root/"released.json",dict(time=time.time()))
