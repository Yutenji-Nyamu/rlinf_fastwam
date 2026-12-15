"""Repeat a single missing benchmark without rerunning the template set."""
from pathlib import Path
from sim_two_wave import s, sys, wave
if __name__=="__main__":
    root=Path(sys.argv[1])
    conf=s.read(root.parent.parent/"queue.json")
    assert conf["stage"]=="simulator_replay" and Path(conf["directory"])==root
    assert not (root/"DG/unpaced/wave.json").exists()
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(1) as pool:
        job=pool.submit(wave,root,"DG","unpaced")
        import time
        trial=root/"src/sim_twin_color.py"
        while not job.done() and not trial.exists():
            time.sleep(2)
        if trial.exists() and not job.done():
            import sim_twin_color
            sim_twin_color.benchmark(root)
        job.result()
