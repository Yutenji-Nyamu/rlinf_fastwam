"""Shared GAR prefix test and training adapter. Invoke from the existing exclusive queue."""
import statistics
import subprocess
import time

from gar_guided126 import B, GAR, read, save

WORK = GAR / "shared130"


def prepare(ckpt):
    from gar_train117 import build, entry, production, q
    from omegaconf import OmegaConf
    job = WORK / "guided"
    job.mkdir()
    _, cfg, _ = build("guided", ckpt)
    production(cfg, "guided")
    cfg.runner.logger.log_path = str(WORK)
    cfg.runner.logger.experiment_name = "guided"
    cfg.runner.max_steps = 64
    cfg.runner.save_interval = -1
    cfg.actor.group_name = "Shared130guided"
    driver = entry(job)
    path = job / "size_entry.py"
    text = path.read_text().replace("from gar_worker117 import GarWorker as SizeWorker",
                                   "from gar_probe130 import SharedProbe130 as SizeWorker")
    text = text.replace("runner.run()", "actor.measure123().wait()")
    assert "SharedProbe130" in text and "actor.measure123().wait()" in text
    path.write_text(text)
    OmegaConf.save(cfg, job / "size_ranking.yaml")
    cmd = [q.PY, "-Bu", str(driver), "--config-dir", str(job), "--config-name", "size_ranking",
           "--runtime", str(B / "rlinf"), "--receipt-dir", str(job),
           "--namespace", "VisualSteeringSftShared130"]
    from gar_train117 import ENV as trainer_env
    with (job / "driver.log").open("xb") as stream:
        proc = subprocess.Popen(cmd, cwd=B, env=trainer_env, stdin=subprocess.DEVNULL,
                                stdout=stream, stderr=subprocess.STDOUT)
        try:
            code = proc.wait(timeout=480)
        except subprocess.TimeoutExpired:
            proc.terminate()
            code = proc.wait(timeout=155)
    assert read(job / "outcome.json")["cleanup_completed"] and code == 0
    trials = [read(job / f"shared-{i}.json") for i in range(2)]
    assert sum(t["params"] for t in trials) == 693436448
    keys = set()
    for t in trials:
        for name, values in t["runs"].items():
            assert values["equal"]
            if name != "private":
                bank = values["bank"]
                assert bank.get("shared130") and not bank.get("error") and not bank["conflicts"]
                keys.add(bank["prefix_key"])
                if name == "reopen":
                    assert all(values["warm"]) and bank["initial_entries"] and not bank["rank_writes"]
    assert len(keys) == 1
    times = {key: statistics.median(max(x, y) for x, y in zip(*[t["runs"][key]["ms"][-10:]
             for t in trials])) for key in ("private","shared","reopen")}
    print("matched", times, flush=True)
    save(WORK / "parity.json", dict(equal=True, key=keys.pop(), timing=times, time=time.time(),
                                   enable=times["reopen"] < 1.08 * times["private"]))


def go(target):
    import gar_train117 as train
    parity_file = WORK / "parity.json"
    parity = read(parity_file) if parity_file.exists() else {}
    if parity.get("enable"):
        base, entry = train.production, train.entry
        from omegaconf import open_dict
        def configure(cfg, phase):
            base(cfg, phase)
            with open_dict(cfg.actor):
                cfg.actor.gar_shared130 = True
        def launch(run, use_prefix=False):
            driver = entry(run, use_prefix)
            path = run / "size_entry.py"
            text = path.read_text().replace("from gar_prefix125 import", "from gar_prefix130 import")
            assert "from gar_prefix130 import" in text
            path.write_text(text)
            # Once per actual launch, before Ray actors start. A warm bank is a no-op.
            try:
                subprocess.run(["/usr/bin/python3", "-I", "-B", str(B / "training/gar_snapshot132.py"),
                                "restore", str(parity.get("key", ""))], check=True)
            except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                print("GAR snapshot restore failed; using on-demand cache:", exc, flush=True)
            return driver
        train.production, train.entry = configure, launch
    print("continuing from", target, "shared", train.production.__name__, flush=True)
    train.run()
