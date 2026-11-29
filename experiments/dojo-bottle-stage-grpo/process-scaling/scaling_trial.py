"""Fixed-action scaling test at the same 32-lane training boundary as the original replay."""
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

ROOT = Path(os.environ.get("DOJO_SCALING_DIR",Path(__file__).resolve().parent))
TAPE = Path(os.environ.get("DOJO_BENCH_TAPE",ROOT.parent / "dojo-perf-ab56" / "tape.npz"))

def save(path, data):
    temp = path.with_suffix(".pending")
    temp.write_text(json.dumps(data))
    temp.replace(path)

def child(cfg, script, box, size, index, socket, extra_env, port_base):
    argv = list(sys.argv[1:])
    argv[argv.index("--num_envs") + 1] = str(size)
    argv[argv.index("--port") + 1] = str(port_base + 10 * cfg["gpu"] + index)
    pos = argv.index("--kit_args") + 1
    kit = [f"--/app/userConfigPath={box}/user.config.json" if k.startswith("--/app/userConfigPath=") else k for k in argv[pos].split()]
    argv[pos] = " ".join([*kit, f"--/log/file={box}/kit.log"])
    shadow = dict(cfg, num_envs=size, output=str(box), socket=str(socket), fresh_process_per_wave=False)
    save(box / "cfg.json", shadow)
    env = {**os.environ, **extra_env, "DOJO_GRPO_NATIVE_CONFIG":str(box / "cfg.json"), "DOJO_RESET_PAIR_CHILD":str(box)}
    with (box / "simulator.log").open("w") as log:
        return subprocess.Popen([sys.executable, "-uB", str(script), *argv], env=env, stdout=log, stderr=subprocess.STDOUT)

def finish(workers):
    for proc in workers:
        if proc.poll() is None:
            proc.terminate()
    for proc in workers:
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

def enough_for_eight(run, gpu):
    # Use the actual whole-board high-water marks, including this run's resident learner.
    samples = ROOT / "vram.jsonl"
    if not samples.exists():
        return None
    windows = [json.loads((run / f"workers{p}" / "case.json").read_text()) for p in (2, 4)]
    rows = [json.loads(line) for line in samples.read_text().splitlines() if line.endswith("}")]
    peaks = [max((r["cards"][str(gpu)][0] for r in rows if w["start"] <= r["time"] <= w["end"]), default=0) for w in windows]
    if not all(peaks):
        return None
    total = rows[-1]["cards"][str(gpu)][1]
    predicted = peaks[1] + 2 * max(0, peaks[1] - peaks[0])
    return dict(two=peaks[0], four=peaks[1], projected_eight=predicted, board=total, admitted=predicted+2048<total)

def before(cfg, script):
    gpu = cfg["gpu"]
    if not (ROOT / "armed").is_file() or os.environ.get("DOJO_RESET_PAIR_CHILD") or gpu not in (5,6):
        return
    assert os.environ.get("DOJO_PRIVATE_GPU_VIEW") == cfg["device_view"]["uuid"]
    run = ROOT / f"gpu{gpu}"
    try:
        run.mkdir()
    except FileExistsError:
        return
    try:
        for n in ((2, 4, 8) if gpu == 5 else (4, 2, 1)):
            if not (ROOT / "armed").is_file():
                break
            if n == 8:
                estimate = enough_for_eight(run, gpu)
                if estimate:
                    save(run / "eight-memory.json", estimate)
                    if not estimate["admitted"]:
                        continue
            base = run / f"workers{n}"
            base.mkdir()
            (base / "active-renderer.json").write_bytes((Path(cfg["output"]).parent / "active-renderer.json").read_bytes())
            start = time.time()
            save(base / "started.json", {"time":start})
            workers = []
            try:
                for i in range(n):
                    box = base / f"part{i}"
                    box.mkdir()
                    save(box / "spec.json", dict(processes=n, index=i, horizon=200))
                    workers.append(child(dict(cfg, bottle_geometry=False), script, box, 32//n, i, box/"unused.sock",
                                         {"DOJO_SCALING_CHILD":"1", "ROBODOJO_RUN_ID":f"scale_g{gpu}_w{n}_p{i}"}, 60200))
                while time.time() - start < 720 and (ROOT/"armed").is_file():
                    if all((base/f"part{i}/result.json").is_file() for i in range(n)):
                        break
                    if any(w.poll() is not None and not (base/f"part{i}/result.json").is_file() for i,w in enumerate(workers)):
                        break
                    time.sleep(1)
            finally:
                finish(workers)
                save(base/"case.json", dict(start=start, end=time.time(), reports=sum((base/f"part{i}/result.json").is_file() for i in range(n)), exits=[p.returncode for p in workers]))
    finally:
        save(run / "replay-done.json", {"time":time.time()})
        try:
            if (ROOT/"policy-enabled").exists() and (ROOT/"armed").exists():
                from scaling_policy import start
                start(cfg, script)
        finally:
            save(run / "released.json", {"time":time.time()})

def replay(loop, path):
    import hashlib
    import numpy as np
    from bottle_geometry import reuse_bottom, static_box_reader
    from utils.transformer import calc_polygon
    if os.environ.get("DOJO_SCALING_POLICY"):
        loop.pools["train"] = loop.pools["eval"]
        loop.invalid_layouts["train"] = set()
        reset = loop.reset
        def with_geometry(request):
            packet = reset(request)
            parser = loop.env.reward_manager.func_parser
            reader = static_box_reader(parser.layout_manager)
            parser.is_A_on_B_bottom = lambda args: reuse_bottom(parser,args,calc_polygon,reader)
            return packet
        loop.reset = with_geometry
        return loop.serve()
    box = Path(path)
    spec = json.loads((box/"spec.json").read_text())
    n, index = spec["processes"], spec["index"]
    widths = spec.get("widths", [32//n]*n)
    size = widths[index]
    start_lane = sum(widths[:index])
    lanes = slice(start_lane, start_lane+size)
    with np.load(TAPE) as data:
        actions, layouts = data["actions"][lanes], data["layouts"][lanes].tolist()
    loop.pools["train"] = loop.pools["eval"]
    loop.invalid_layouts["train"] = set()
    started = time.time()
    packet = loop.reset(dict(mode="train", layout_ids=layouts, group_size=min(8,size), request_id=2026112902))
    reset_end = time.time()
    parser = loop.env.reward_manager.func_parser
    reader = static_box_reader(parser.layout_manager)
    parser.is_A_on_B_bottom = lambda args: reuse_bottom(parser, args, calc_polygon, reader)
    chunks = []
    histories = [hashlib.sha256() for _ in range(size)]
    def meet(step):
        (box/f"q{step}.ready").touch()
        while not all((box.parent/f"part{i}/q{step}.ready").exists() for i in range(n)):
            time.sleep(.03)
    meet(0)
    go = time.time()
    cpu = time.process_time()
    for offset in range(0, spec["horizon"], 50):
        rsp = loop.step(dict(mode="train",actions=actions[:,offset:offset+50],capture_every_action=False))
        for i, digest in enumerate(histories):
            for field in ("rewards","terminations","truncations"):
                digest.update(np.ascontiguousarray(rsp[field][i]).tobytes())
        chunks.append(dict(end=offset+50, seconds=rsp["trial_seconds"], counts=list(map(int,rsp["counts"])), bottles=list(map(int,loop.env.reward_manager.score_completed_count[:size])), success=list(map(bool,rsp["success"]))))
        save(box/"chunks.json", chunks)
        meet(offset+50)
    end = time.time()
    pss = next((int(l.split()[1]) for l in Path("/proc/self/smaps_rollup").read_text().splitlines() if l.startswith("Pss:")), None)
    save(box/"result.json",dict(start=started,reset_end=reset_end,go=go,end=end,cpu_seconds=time.process_time()-cpu,peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,pss_KiB=pss, layouts=packet["audit"]["layouts"],delivered=packet["audit"]["layout_ids"],prompts=list(packet["obs"]["task_descriptions"]), stage_mask_digest=[x.hexdigest() for x in histories], chunks=chunks, profile=dict(rsp["trial_profile"])))
