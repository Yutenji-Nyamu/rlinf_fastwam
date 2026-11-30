"""Run matched two-GPU blocks, then give the existing owner back both GPUs."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import time
import traceback

def run_job(root, full, plan):
    sys.path.insert(0, str(root))
    import ab_runner as runner
    assert sorted(card[0] for card in full) == [5, 6]
    formal = Path(plan["training_source"]).parent
    runner.save(root/"started.json", dict(time=time.time(),step=runner.read(root/"ready.json")["step"]))
    def run(card, mode):
        try:
            runner.run_one(card, root, formal, plan, mode)
        except Exception:
            (root/f"error-g{card[0]}-{mode}.txt").write_text(traceback.format_exc())
            return False
        return True
    try:
        with ThreadPoolExecutor(2) as pool:
            for mode in ("threads32", "threads16", "repeat32"):
                futures = [pool.submit(run,card,mode) for card in full]
                if not all([f.result() for f in futures]):
                    break
    finally:
        runner.save(root/"released.json", dict(time=time.time()))
