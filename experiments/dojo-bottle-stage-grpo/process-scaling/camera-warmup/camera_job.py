"""Two paired positions on each card, reversing test order between cards."""
from concurrent.futures import ThreadPoolExecutor
import importlib.util
from pathlib import Path
import time
import traceback

def run_job(root, full, plan):
    spec = importlib.util.spec_from_file_location("warmup_ab_runner", root/"ab_runner.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    assert sorted(card[0] for card in full) == [5, 6]
    runner.save(root/"started.json", dict(time=time.time(),step=runner.read(root/"ready.json")["step"]))
    def card_runs(card):
        modes = ("repeat","fast10") if card[0] == 5 else ("fast10","repeat")
        for mode in modes:
            try:
                runner.run_one(card, root, Path(plan["training_source"]).parent, plan, mode)
            except Exception:
                (root/f"error-g{card[0]}-{mode}.txt").write_text(traceback.format_exc())
    try:
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(card_runs,full))
    finally:
        runner.save(root/"released.json",dict(time=time.time()))
