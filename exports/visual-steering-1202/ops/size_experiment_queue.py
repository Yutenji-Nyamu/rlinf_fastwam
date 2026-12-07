"""Size-ranking owner. Results live on Data2; GRPO is last and resumes its saved run."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from size_runtime import B, OUT, setting

OPS = B / "ops"
BASE = Path("/data/chenyiteng/models/rlinf-native/sidney-pi05-robotwin-e49e2ab")
PY = "/home/chenyiteng/venvs/rlinf-7d07-openpi-robotwin/bin/python"
STATE = B / "size-ranking-1207"
CARDS = (5, 6)
STEPS = 2000


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def status(stage, **values):
    save(STATE / "queue.json", dict(pid=os.getpid(), time=time.time(), stage=stage, **values))


def port_open(port):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            return True
    except OSError:
        return False


def stop_process(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(25)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def start_service(stack, cmd, port, log):
    if port_open(port):
        raise RuntimeError(f"Port {port} already in use before launch")
    stream = stack.enter_context(log.open("ab"))
    proc = subprocess.Popen(cmd, cwd=B, stdout=stream, stderr=subprocess.STDOUT)
    stack.callback(stop_process, proc)
    return port, proc, log


def wait_services(services):
    deadline = time.monotonic() + 360
    for port, proc, log in services:
        while not port_open(port):
            if proc.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(f"Service {port} failed. Inspect {log}")
            time.sleep(1)


def cohort(name):
    initial, count = {"formal": (380000, 128), "dev": (371000, 8), "teacher": (372000, 8)}[name]
    path = OUT / f"seeds-{name}.json"
    if not path.exists():
        save(path, {"seeds": list(range(initial, initial + count)), "rejected": []})
    return path, read(path)


def reap_unfinished(out, seed):
    scene = out / f"seed-{seed}"
    if scene.exists() and not (scene / "result.json").exists():
        archive = out / "attempts"
        archive.mkdir(exist_ok=True)
        scene.rename(archive / f"seed-{seed}-{time.time_ns()}")


def wave(card, condition, seeds, out, model, policy_port, sam_port):
    for seed in seeds:
        reap_unfinished(out, seed)
    cmd = [sys.executable, str(OPS/"size_runtime.py"), str(card), "episode",
           "--condition", condition, "--checkpoint", str(model),
           "--policy-endpoint", f"http://127.0.0.1:{policy_port}", "--output", str(out)]
    if condition == "B":
        cmd += ["--sam-endpoint", f"http://127.0.0.1:{sam_port}"]
    wave_id = f"{time.time_ns()}-g{card}"
    started = time.monotonic()
    last_activity = started
    newest_artifact = 0
    timed_out = False
    # Share one model per card, distribute the simulator's Python and rendering
    # work across processes. A six-scene single-interpreter run was CPU limited.
    lanes = min(4, (len(seeds)+11)//12) if condition=="A" else min(2,(len(seeds)+7)//8)
    with ExitStack() as stack:
        workers=[]
        for i in range(lanes):
            log=stack.enter_context((out/f"wave-{wave_id}-{i}.log").open("wb"))
            worker=subprocess.Popen([*cmd,"--seeds",*map(str,seeds[i::lanes])],cwd=B,stdout=log,stderr=subprocess.STDOUT)
            workers.append(worker)
            stack.callback(stop_process,worker)
        peak = 0
        while any(p.poll() is None for p in workers):
            # Each reset and each new input/observer/result changes that seed's directory.
            # A single hung native thread must not strand the other completed seeds.
            times = [(out/f"seed-{s}").stat().st_mtime_ns for s in seeds if (out/f"seed-{s}").is_dir()]
            if times and max(times)>newest_artifact:
                newest_artifact = max(times)
                last_activity = time.monotonic()
            if time.monotonic()-last_activity > 720:
                timed_out = True
                for worker in workers:
                    stop_process(worker)
                break
            value = subprocess.run(["nvidia-smi", "-i", str(card), "--query-gpu=memory.used",
                                    "--format=csv,noheader,nounits"], capture_output=True, text=True)
            if value.returncode == 0 and value.stdout.strip().isdigit():
                peak = max(peak, int(value.stdout))
            time.sleep(5)
    done = [s for s in seeds if (out/f"seed-{s}/result.json").exists()]
    invalid = [s for s in seeds if (out/f"seed-{s}/reset-rejected.json").exists()]
    seconds = time.monotonic() - started
    # The runner can start fewer than requested when rendering memory fills up.
    receipt = dict(card=card, requested=len(seeds), completed=done, invalid=invalid,
                   code=next((p.returncode for p in workers if p.returncode),0), lanes=lanes,
                   stalled=timed_out, peak_mib=peak, seconds=seconds,
                   completed_per_hour=round(len(done)*3600/seconds, 2))
    save(out/f"wave-{wave_id}.json", receipt)
    return receipt


def evaluate(label, model, condition, split):
    out = OUT / "evaluation" / label / split / condition
    out.mkdir(parents=True, exist_ok=True)
    if (out/"summary.json").exists():
        return read(out/"summary.json")
    path, group = cohort(split)
    master = label == "base" and condition == "A"
    if split == "dev":
        master = label == "raw-step-500" and condition == "A"
    if split == "teacher":
        master = label == "single-task" and condition == "A"
    caps = {"A": 48, "B": 16}
    # In the first full-size wave, try two widths side by side; compare fresh equivalent
    # seed slices, include simulator initialization and discard infrastructure failures.
    standard = caps[condition]
    widths = [standard, standard]
    speed_path = OUT / f"capacity-{condition}.json"
    if speed_path.exists():
        widths = [read(speed_path)["chosen"]] * 2
    elif split == "formal":
        widths = [standard, standard // 2]
    tries = {}
    with ExitStack() as stack, ThreadPoolExecutor(max_workers=2) as threads:
        services = []
        for card in CARDS:
            port = 63580 + card
            services.append(start_service(stack, [sys.executable, str(OPS/"size_runtime.py"), str(card), "policy",
                "--model-path", str(model), "--rlinf-repo", setting("--pi05-rlinf-repo"), "--port", str(port),
                "--max-batch", str(standard), "--metrics", str(out/f"batches-g{card}.jsonl")], port, out/f"policy-g{card}.log"))
            if condition == "B":
                port = 18980 + card
                services.append(start_service(stack, ["bash", str(OPS/"start_size_sam.sh"), str(card), str(port)],
                                              port, out/f"sam-g{card}.log"))
        wait_services(services)
        while True:
            pending = [s for s in group["seeds"] if not (out/f"seed-{s}/result.json").exists()]
            if not pending:
                break
            status("evaluation", label=label, condition=condition, split=split, complete=len(group["seeds"])-len(pending),
                   target=len(group["seeds"]), directory=str(out), widths=widths)
            futures = []
            # Stripe seeds so both cards participate even in an 8-scene development run.
            assignments = [pending[i::2][:widths[i]] for i in range(2)]
            for card, seeds in zip(CARDS, assignments):
                if seeds:
                    futures.append(threads.submit(wave, card, condition, seeds, out, model, 63580+card, 18980+card))
            receipts = [f.result() for f in futures]
            if not speed_path.exists() and split == "formal" and len(receipts)==2 and all(
                    r["code"]==0 and len(r["completed"])>=3 for r in receipts):
                best = max(receipts, key=lambda r: r["completed_per_hour"])
                chosen = len(best["completed"]) + len(best["invalid"])
                save(speed_path, dict(chosen=chosen, trials=receipts, unit="valid episodes per card-hour including reset"))
                widths = [chosen, chosen]
            for i, r in enumerate(receipts):
                for seed in r["invalid"]:
                    if not master:
                        raise RuntimeError(f"An accepted comparison seed {seed} now failed native reset: {out}")
                    group["rejected"].append(seed)
                    group["seeds"][group["seeds"].index(seed)] = max(group["seeds"]+group["rejected"])+1
                    save(path, group)
                # Seeds not allocated due to the memory guard simply roll into the next wave.
                failed = [s for s in assignments[i] if (out/f"seed-{s}/error.json").exists()]
                if r["code"] and not failed and not r["completed"] and not r["invalid"]:
                    failed = [assignments[i][0]]
                for s in failed:
                    tries[s] = tries.get(s, 0) + 1
                    if tries[s] >= 3:
                        raise RuntimeError(f"Repeated episode infrastructure failure for {s} in {out}")
                if r["code"]:
                    widths[i] = max(1, widths[i]//2)
    rows = [read(out/f"seed-{s}/result.json") for s in group["seeds"]]
    summary = dict(label=label, checkpoint=str(model), n=len(rows), success=sum(x["native_success"] for x in rows),
                   callbacks=sum(x["callbacks"] for x in rows), interventions=sum(x["interventions"] for x in rows),
                   unassisted_success=sum(x["native_success"] and not x["interventions"] for x in rows))
    save(out/"summary.json", summary)
    return summary


def train(stage, length=16, source=None, first_prompt=None):
    name = stage if not stage.startswith("prompt") else f"{stage}-{length}"
    folder = OUT / "training" / name
    last = folder/"checkpoints"/f"global_step_{STEPS}"/"size_complete.json"
    if last.exists():
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    status("training", job=name, directory=str(folder))
    cmd = [PY, "-uB", str(B/"training/size_train.py"), stage, "--length", str(length),
           "--steps", str(STEPS), "--save-every", "500", "--output", str(folder)]
    if source:
        cmd += ["--model-path", str(source)]
    if first_prompt:
        cmd += ["--task-prompt", str(first_prompt)]
    with (folder/"owner.log").open("ab") as log:
        subprocess.run(cmd, cwd=B, stdout=log, stderr=subprocess.STDOUT, check=True)
    if not last.exists():
        raise RuntimeError(f"Missing the completed checkpoint for {name}")
    return folder


def select(folder, condition):
    name = folder.name
    path = folder/"selected.json"
    if path.exists():
        return Path(read(path)["checkpoint"])
    candidates = []
    for step in range(500, STEPS+1, 500):
        ckpt = folder/"checkpoints"/f"global_step_{step}"
        score = evaluate(f"{name}-step-{step}", ckpt, condition, "dev")
        candidates.append(dict(step=step, checkpoint=str(ckpt), **{k:score[k] for k in ("n","success")}))
    best = max(candidates, key=lambda x:(x["success"],-x["step"]))
    save(path, dict(**best, candidates=candidates))
    return Path(best["checkpoint"])


def both(label, model):
    formal = OUT/"evaluation"/label/"formal"
    for condition in ("A","B"):
        evaluate(label, model, condition, "formal")
    subprocess.run([PY,"-uB",str(OPS/"size_eval_report.py"),str(formal),str(cohort("formal")[0])],check=True)


def run():
    accept = OUT/"harness-acceptance.json"
    while not accept.exists() or not read(accept).get("ready"):
        status("harness_debug", receipt=str(accept))
        time.sleep(15)
    both("base", BASE)
    raw = select(train("raw"), "A")
    both("single-task", raw)
    evaluate("single-task", raw, "A", "teacher")
    status("expert_failure_recovery", split="teacher", scenes=8)
    subprocess.run([PY, "-uB", str(OPS/"size_dev_recovery.py"),
                    "--dev", str(OUT/"evaluation/single-task/teacher/A"),
                    "--output", str(OUT/"dev-recovery")], cwd=B,check=True)
    guide = select(train("guide", source=raw), "B")
    evaluate("guided", guide, "B", "formal")
    finalists = []
    for length in (8,16,32):
        task_folder = train("prompt-task", length)
        first = select(task_folder, "A")
        guide_folder = train("prompt-guide", length, first_prompt=first)
        guided = select(guide_folder, "B")
        finalists.append((length, guided, read(guide_folder/"selected.json")["success"]))
    length, guided, _ = max(finalists, key=lambda x:(x[2],-x[0]))
    save(OUT/"selected-prompts.json", {"candidates":[[a,str(b),c] for a,b,c in finalists], "length":length})
    evaluate(f"prompts-{length}", guided, "B", "formal")
    save(STATE/"complete.json", {"complete":True,"time":time.time(),"output":str(OUT)})
    subprocess.run([PY,"-uB",str(OPS/"size_gpu_handoff.py"),"resume"], cwd=B, check=True)
    status("complete", output=str(OUT))


if __name__ == "__main__":
    STATE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (STATE/"owner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if read(STATE/"grpo-handoff.json")["state"] not in ("paused","resumed"):
            raise RuntimeError("GPU handoff is incomplete")
        try:
            run()
        except Exception as exc:
            import traceback
            status("error", error=str(exc), traceback=traceback.format_exc())
            raise
