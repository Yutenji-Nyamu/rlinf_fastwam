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

from size_runtime import B, OUT, EVALUATION, FULL_SAVE_INTERVAL, PROMPT_SAVE_INTERVAL, SFT_STEPS, setting

OPS = B / "ops"
BASE = Path("/data/chenyiteng/models/rlinf-native/sidney-pi05-robotwin-e49e2ab")
PY = "/home/chenyiteng/venvs/rlinf-7d07-openpi-robotwin/bin/python"
STATE = B / "size-ranking-1207"
CARDS = (5, 6)
STEPS = SFT_STEPS
FORMAL_SCENES = 96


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
    for port, proc, log in services:
        last_progress = time.monotonic()
        previous = None
        while not port_open(port):
            code = proc.poll()
            if code is not None:
                raise RuntimeError(f"Service {port} exited with code {code}. Inspect {log}")
            try:
                io = dict(row.split(": ") for row in Path(f"/proc/{proc.pid}/io").read_text().splitlines())
                progress = (log.stat().st_size, int(io["read_bytes"])//(4*1024**2), int(io["rchar"])//(4*1024**2))
            except FileNotFoundError:
                continue
            if progress != previous:
                previous, last_progress = progress, time.monotonic()
            if time.monotonic()-last_progress > 360:
                raise RuntimeError(f"Service {port} has made no loading progress for 360s. Inspect {log}")
            time.sleep(1)


def cohort(name,label=None):
    if name=="formal" and label not in (None,"base"):
        guided=label=="guided" or label.startswith("prompt-guide-")
        name="formal-guidance" if guided else "formal-sorting"
    path = EVALUATION / f"seeds-{name}.json"
    if not path.exists():
        if name in ("formal-guidance","formal-sorting"):
            branch="B" if name=="formal-guidance" else "A"
            width=read(OUT/f"capacity-{branch}.json")["chosen"]
            wave=len(CARDS)*width
            n=FORMAL_SCENES
            if branch=="A":
                base=cohort("formal","base")[1]["seeds"]
                seeds=base[:n]+list(range(max(base)+1,max(base)+1+max(0,n-len(base))))
            else:
                seeds=list(range(385000,385000+n))
            save(path,dict(seeds=seeds,rejected=[],environments_per_card=width,
                           planned_valid_episodes=n,full_waves=n//wave,remainder=n%wave))
        else:
            initial,count={"formal":(384000,FORMAL_SCENES),"dev":(371000,8)}[name]
            save(path, {"seeds": list(range(initial, initial + count)), "rejected": []})
    return path, read(path)


def reap_unfinished(out, seed):
    scene = out / f"seed-{seed}"
    if scene.exists() and not (scene / "result.json").exists():
        archive = out / "attempts"
        archive.mkdir(exist_ok=True)
        scene.rename(archive / f"seed-{seed}-{time.time_ns()}")


def distribute_wave(pending, widths):
    slots = [card for i in range(max(widths)) for card, width in enumerate(widths) if i < width]
    assigned = [[] for _ in widths]
    for card, seed in zip(slots, pending):
        assigned[card].append(seed)
    return assigned


def next_harness_probe(capacity, available_seeds):
    if capacity.get("chosen") != 16 or "larger_probe" in capacity or available_seeds < 32:
        return None
    trials = {r["requested"]:r for r in capacity["trials"] if len(r["completed"]) == r["requested"]}
    if not {8, 16}.issubset(trials):
        return None
    added_memory = trials[16]["peak_mib"] - trials[8]["peak_mib"]
    projected = trials[16]["peak_mib"] + 2 * added_memory
    totals = subprocess.check_output(["nvidia-smi", "-i", "5,6", "--query-gpu=memory.total",
                                      "--format=csv,noheader,nounits"], text=True)
    if added_memory <= 0 or projected + 8000 > min(map(int, totals.split())):
        return None
    return dict(width=32, predicted_peak_mib=projected, guard_mib=8000)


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
    lanes = min(4, (len(seeds)+11)//12) if condition=="A" else min(4,(len(seeds)+7)//8)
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


def summarize(out,group,label,model):
    rows=[read(out/f"seed-{s}/result.json") for s in group["seeds"]]
    summary=dict(label=label,checkpoint=str(model),n=len(rows),success=sum(x["native_success"] for x in rows),
                 callbacks=sum(x["callbacks"] for x in rows),interventions=sum(x["interventions"] for x in rows),
                 agent_errors=sum(x.get("agent_unavailable",0) for x in rows),
                 unassisted_success=sum(x["native_success"] and not x["interventions"] for x in rows))
    save(out/"summary.json",summary)
    return summary


def evaluate(label, model, condition, split):
    out = EVALUATION / label / split / condition
    out.mkdir(parents=True, exist_ok=True)
    path, group = cohort(split,label)
    if (out/"summary.json").exists():
        previous=read(out/"summary.json")
        if Path(previous["checkpoint"]).resolve()!=Path(model).resolve():
            raise ValueError(f"Evaluation {out} already belongs to {previous['checkpoint']}")
        if previous["n"]==len(group["seeds"]):
            return previous
        save(out/f"summary-original{previous['n']}.json",previous)
    if all((out/f"seed-{s}/result.json").exists() for s in group["seeds"]):
        return summarize(out,group,label,model)
    master = (label,condition) in (("base","A"),("guided","B"))
    if split == "dev":
        master = label == "raw-step-500" and condition == "A"
    caps = {"A": 48, "B": 16}
    # In the first full-size wave, try two widths side by side; compare fresh equivalent
    # seed slices, include simulator initialization and discard infrastructure failures.
    standard = caps[condition]
    widths = [standard, standard]
    speed_path = OUT / f"capacity-{condition}.json"
    probe = None
    if speed_path.exists():
        capacity = read(speed_path)
        standard = capacity["chosen"]
        widths = [standard] * len(CARDS)
        if condition == "B" and split == "formal":
            remaining = sum(not (out/f"seed-{seed}/result.json").exists() for seed in group["seeds"])
            probe = next_harness_probe(capacity, remaining)
            if probe:
                standard = probe["width"]
                widths = [standard, min(capacity["chosen"], remaining-standard)]
    elif split == "formal":
        widths = [standard, standard // 2]
    tries = {}
    existing=sum((out/f"seed-{seed}"/"result.json").is_file() for seed in group["seeds"])
    status("loading_policy",label=label,condition=condition,split=split,complete=existing,
           target=len(group["seeds"]),directory=str(out),widths=widths)
    with ExitStack() as stack, ThreadPoolExecutor(max_workers=2) as threads:
        services = []
        for card in CARDS:
            port = 63580 + card
            services.append(start_service(stack, [sys.executable, str(OPS/"size_runtime.py"), str(card), "policy",
                "--model-path", str(model), "--rlinf-repo", setting("--pi05-rlinf-repo"), "--port", str(port),
                "--max-batch", str(max(32,standard) if condition=="B" else standard),
                "--metrics", str(out/f"batches-g{card}.jsonl")], port, out/f"policy-g{card}.log"))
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
            assignments = distribute_wave(pending, widths)
            for card, seeds in zip(CARDS, assignments):
                if seeds:
                    futures.append(threads.submit(wave, card, condition, seeds, out, model, 63580+card, 18980+card))
            receipts = [f.result() for f in futures]
            if probe:
                capacity = read(speed_path)
                choices = [r for r in capacity["trials"] + receipts
                           if r["code"] == 0 and len(r["completed"]) == r["requested"]]
                best = max(choices, key=lambda r:r["completed_per_hour"])
                width = best["requested"]
                capacity.update(chosen=width, larger_probe=probe, trials=capacity["trials"]+receipts)
                save(speed_path, capacity)
                widths, probe = [width]*len(CARDS), None
            if not speed_path.exists() and split == "formal" and len(receipts)==2 and all(
                    r["code"]==0 and len(r["completed"])>=3 for r in receipts):
                best = max(receipts, key=lambda r: r["completed_per_hour"])
                chosen = len(best["completed"]) + len(best["invalid"])
                capacity = dict(chosen=chosen, trials=receipts, unit="valid episodes per card-hour including reset")
                save(speed_path, capacity)
                widths = [chosen, chosen]
                if condition == "B":
                    remaining = len(pending) - sum(len(r["completed"]) for r in receipts)
                    probe = next_harness_probe(capacity, remaining)
                    if probe:
                        widths = [probe["width"], min(chosen, remaining-probe["width"])]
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
    return summarize(out,group,label,model)


def train(stage, length=16, source=None, first_prompt=None, steps=STEPS, feedback_labels=()):
    name = f"action-expert-{stage}" if not stage.startswith("prompt") else f"{stage}-{length}"
    folder = OUT / "training" / name
    last = folder/"checkpoints"/f"global_step_{steps}"/"size_complete.json"
    if last.exists():
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    status("training", job=name, directory=str(folder), target=steps)
    cmd = [PY, "-uB", str(B/"training/size_train.py"), stage, "--length", str(length),
           "--steps", str(steps), "--save-every", str(PROMPT_SAVE_INTERVAL if stage.startswith("prompt") else FULL_SAVE_INTERVAL),
           "--output", str(folder), "--extend"]
    if source:
        cmd += ["--model-path", str(source)]
    if first_prompt:
        cmd += ["--task-prompt", str(first_prompt)]
    for label in feedback_labels:
        cmd += ["--feedback",str(OUT/"feedback"/label)]
    with (folder/"owner.log").open("ab") as log:
        subprocess.run(cmd, cwd=B, stdout=log, stderr=subprocess.STDOUT, check=True)
    if not last.exists():
        raise RuntimeError(f"Missing the completed checkpoint for {name}")
    return folder


def select_by_loss(folder):
    subprocess.run([PY,"-uB",str(OPS/"size_fit_curve.py"),str(folder)],cwd=B,check=True)
    curve=read(folder/"fit-curve.json")
    candidates=curve["loss_checkpoints"]
    if not candidates or candidates[-1]["step"]!=curve["last_update"]:
        raise RuntimeError("Missing loss for the final complete checkpoint")
    best=min(candidates,key=lambda row:(row["mean_loss_500"],row["step"]))
    save(folder/"selected-by-loss.json",dict(**best,candidates=candidates,
                                             metric="mean train/loss over preceding 500 updates"))
    return Path(best["checkpoint"])


def previous_sorting_evaluations():
    """Keep the exact 5k policies and their rollout namespaces across a restart."""
    saved = {}
    for name in ("action-expert-raw","prompt-task-8","prompt-task-16","prompt-task-32"):
        folder = OUT/"training"/name
        archive = folder/"selected-through-5000.json"
        if not archive.exists():
            selection = folder/"selected-by-loss.json"
            if not selection.exists():
                continue
            candidates = [row for row in read(selection)["candidates"] if row["step"]<=5000]
            if not candidates or max(row["step"] for row in candidates)!=5000:
                continue
            best = min(candidates,key=lambda row:(row["mean_loss_500"],row["step"]))
            save(archive,dict(**best,through=5000))
        saved[name] = Path(read(archive)["checkpoint"])
    return saved


def both(label, model):
    formal = EVALUATION/label/"formal"
    for condition in ("A","B"):
        evaluate(label, model, condition, "formal")
    if not (formal/"paired.json").exists():
        subprocess.run([PY,"-uB",str(OPS/"size_eval_report.py"),str(formal),str(cohort("formal",label)[0])],check=True)


def feedback(label,*conditions):
    from size_runtime import TEACHER_VERSION
    target=OUT/"feedback"/label
    complete=target/"round-complete.json"
    bank,seeds=cohort("formal",label)
    command=[PY,"-uB",str(OPS/"size_feedback_round.py"),label,str(bank),*conditions]
    if not complete.is_file() or read(complete).get("teacher_version")!=TEACHER_VERSION:
        status("evaluation_feedback",label=label,branches=conditions,scenes=len(seeds["seeds"]),directory=str(target))
        subprocess.run(command,cwd=B,check=True)
    transient={"infrastructure_error","diagnosis_deferred","pack_error","deferred_data_or_execution_error"}
    pending=read(complete).get("pending",{})
    review=target/"transient-retry.json"
    retry=[scene for scene,result in pending.items() if result in transient]
    if retry and (not review.is_file() or read(review).get("teacher_version")!=TEACHER_VERSION):
        status("evaluation_feedback_retry",label=label,scenes=len(retry),directory=str(target))
        subprocess.run(command,cwd=B,check=True)
        save(review,dict(retried=retry,remaining=read(complete).get("pending",{}),teacher_version=TEACHER_VERSION))


def run():
    accept = OUT/"harness-acceptance.json"
    while not accept.exists() or not read(accept).get("ready"):
        status("harness_debug", receipt=str(accept))
        time.sleep(15)
    both("base", BASE)
    previous = previous_sorting_evaluations()
    raw = select_by_loss(train("raw"))
    raw_label = f"single-task-action-expert-{raw.name.removeprefix('global_step_')}"
    task_prompts = []
    for length in (8, 16, 32):
        folder = train("prompt-task", length)
        model = select_by_loss(folder)
        label = folder.name if previous.get(folder.name)==model else f"{folder.name}-through-{STEPS}"
        task_prompts.append((length, label, model))

    # All four sorting experts learn from the same original 50 demonstrations.
    # Only after evaluating those policies can their rollouts enter the next round.
    policies = {}
    if "action-expert-raw" in previous:
        old = previous["action-expert-raw"]
        policies[f"single-task-action-expert-{old.name.removeprefix('global_step_')}"] = (old,("A","B"))
    for length in (8,16,32):
        label = f"prompt-task-{length}"
        if label in previous:
            policies[label] = (previous[label],("A",))
    policies[raw_label] = (raw,("A","B"))
    for _, label, model in task_prompts:
        policies[label] = (model,("A",))
    for label, (model,conditions) in policies.items():
        if len(conditions)==2:
            both(label,model)
        else:
            evaluate(label, model, "A", "formal")
    feedback("base","A","B")
    for label, (_,conditions) in policies.items():
        feedback(label,*conditions)
    rounds=("base",*policies)
    save(OUT/"feedback"/"round-1-sources.json",dict(round=1,feedback_labels=rounds))

    # The four guided experts must see the same round of data. New successes
    # and corrections from their evaluations go into the following round.
    guide = select_by_loss(train("guide", source=raw, feedback_labels=rounds))
    evaluate("guided", guide, "B", "formal")
    finalists = []
    guided_labels = ["guided"]
    for length, _, first in task_prompts:
        guide_folder = train("prompt-guide", length, first_prompt=first, feedback_labels=rounds)
        guided = select_by_loss(guide_folder)
        evaluate(guide_folder.name, guided, "B", "formal")
        guided_labels.append(guide_folder.name)
        # Compare prompt lengths once each on the same development scenes.
        dev=evaluate(f"{guide_folder.name}-length-choice",guided,"B","dev")
        finalists.append((length,guided,dev["success"]))
    length, guided, _ = max(finalists, key=lambda x:(x[2],-x[0]))
    save(OUT/"selected-prompts.json", {"candidates":[[a,str(b),c] for a,b,c in finalists], "length":length})
    for label in guided_labels:
        feedback(label,"B")
    save(OUT/"feedback"/"round-2-sources.json",dict(round=2,feedback_labels=[*rounds,*guided_labels]))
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
