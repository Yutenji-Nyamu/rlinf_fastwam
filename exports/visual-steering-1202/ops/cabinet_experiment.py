"""Cabinet baseline, 256-row clean SFT and three paired checkpoint evaluations."""
import concurrent.futures
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
import zipfile

from size_official_cohort import (AP, B, UPSTREAM, digest,
                                  environment, native_configuration, read, save)
from size_runtime import OUT

TASK="put_object_cabinet"
DATA=Path("/data2/chenyiteng/visual-steering-20261203/robotwin50")
DIR=OUT.parent/"cabinet-clean-192"
JOB=Path("/data/chenyiteng/models/cabinet-clean-192/prompt-task-256-adamw")
BANK=B/"public/cabinet-train-origin192-v1.json"
SCREEN=DIR/"train-origin-candidates"
LANG=DIR/"training-language.json"


def training_language():
    source=next(r for r in read(DATA/"source_manifest.json")["sources"] if r["name"]==TASK)
    meta=Path(source["canonical_root"])/"meta/episodes.jsonl"
    rows=[json.loads(s) for s in meta.read_text().splitlines()]
    with zipfile.ZipFile(source["native_archive"]) as z:
        info=json.loads(z.read("aloha-agilex_clean_50/scene_info.json"))
        seeds=list(map(int,z.read("aloha-agilex_clean_50/seed.txt").split()))
    if len(seeds)!=50 or len(rows)!=50:raise ValueError("Expected the 50 official cabinet demonstrations")
    data=[dict(episode=r["episode_index"],seed=seeds[r["episode_index"]],text=r["tasks"][0],
               params=info[f"episode_{r['episode_index']}"]["info"],frames=r["length"]) for r in rows]
    save(LANG,data)
    return data


def sentence(params,training,seed):
    rng=random.Random(f"cabinet192/{seed}")
    matches=[r for r in training if r["params"]==params or (
        all(r["params"][k]==params[k] for k in ("{A}","{B}")) and
        not re.search(r"\b(left|right)\b",r["text"],re.I))]
    if matches:
        row=rng.choice(matches)
        return row["text"],row["episode"]
    # A generic training sentence can also be valid for another asset variant.
    from size_official_cohort import valid_training_language
    valid=valid_training_language(params,dict(generator=str(UPSTREAM/"description/utils/generate_episode_instructions.py"),
        templates=str(UPSTREAM/f"description/task_instruction/{TASK}.json"),training=dict(sentences=[r["text"] for r in training])))
    if not valid:return None,None
    text=rng.choice(sorted(valid))
    return text,next(r["episode"] for r in training if r["text"]==text)


def screen_worker(seeds):
    from robotwin.envs.put_object_cabinet import put_object_cabinet
    from robotwin.envs import vector_env
    from robotwin.envs.utils.create_actor import UnStableError
    cfg=native_configuration(TASK);training=read(LANG)
    for seed in seeds:
        task=put_object_cabinet();row=dict(seed=seed,status="infrastructure_error")
        try:
            task.setup_demo(now_ep_num=seed,seed=seed,is_test=True,**cfg)
            xyz=[task.object.get_pose().p.tolist(),list(map(float,task.cabinet.get_functional_point(0)[:3]))]
            info=task.play_once()["info"]
            row.update(play_once=True,plan_success=bool(task.plan_success),check_success=bool(task.check_success()))
            row["status"]="passed" if row["plan_success"] and row["check_success"] else "expert_failed"
            if row["status"]=="passed":
                text,ep=sentence(info,training,seed)
                if text is None:row["status"]="no_matching_training_sentence"
                row.update(text=text,training_episode=ep,initial_xyz=xyz,episode_info=info)
                row["vector_sha256"]=hashlib.sha256(Path(vector_env.__file__).read_bytes()).hexdigest()
        except AssertionError as exc:
            if str(exc)!="target_pose cannot be None for move action.":raise
            row.update(status="expert_failed",plan_success=False,reason="unreachable_target")
        except UnStableError:
            row["status"]="scene_unstable"
        finally:
            task.close_env(clear_cache=True)
        save(SCREEN/f"{seed}.json",row)


def screen():
    if BANK.exists():
        bank=read(BANK)
        if bank["task"]!=TASK or len(set(bank["seeds"]))!=192 or digest(bank["by_seed"])!=bank["sha256"]:
            raise ValueError("Cabinet manifest differs from the frozen evaluation")
        return bank
    training=training_language()
    seeds=[r["seed"] for r in training]
    if len(set(seeds))!=50:raise ValueError("Expected fifty distinct training seeds")
    workers=24
    while True:
        rows={int(p.stem):read(p) for p in SCREEN.glob("*.json")}
        passed,rejected,pending=[],[],[]
        for seed in itertools.chain(seeds,itertools.count(max(seeds)+1)):
            row=rows.get(seed)
            if row is None:pending.append(seed)
            elif row["status"]=="passed":passed.append(row)
            else:rejected.append(dict(seed=seed,status=row["status"]))
            if len(passed)+len(pending)>=192 or len(pending)>=4*workers:break
        if not pending:break
        def launch(i):
            seeds=pending[i::workers]
            if not seeds:return
            with (DIR/f"native-{5+i%2}-lane{i}.log").open("ab") as log:
                cmd=[AP,"-uB",__file__,"screen",*map(str,seeds)]
                for attempt in range(3):
                    todo=[str(s) for s in seeds if not (SCREEN/f"{s}.json").exists()]
                    if not todo:return
                    rc=subprocess.run(cmd[:4]+todo,cwd=B/"rpent",env=environment(5+i%2),stdout=log,stderr=subprocess.STDOUT)
                    if not rc.returncode:return
                raise RuntimeError(f"Cabinet expert screen incomplete near {seeds[0]}")
        with concurrent.futures.ThreadPoolExecutor(workers) as pool:list(pool.map(launch,range(workers)))
    entries={str(r["seed"]):dict(text=r["text"],training_episode=r["training_episode"],initial_xyz=r["initial_xyz"],
             episode_info=r["episode_info"],expert={k:r[k] for k in ("play_once","plan_success","check_success")}) for r in passed}
    hashes={r["vector_sha256"] for r in passed}
    if len(hashes)!=1 or any(e["text"] not in {r["text"] for r in training} for e in entries.values()):
        raise ValueError("Cabinet preflight sources changed")
    bank=dict(task=TASK,protocol="cabinet-train-origin192-v1",seeds=[r["seed"] for r in passed],by_seed=entries,
              training_seeds=seeds,training_scene_overlap=sorted(set(seeds)&{r["seed"] for r in passed}),
              runtime_sources=dict(vector_env=hashes.pop()),rejected=rejected,sha256=digest(entries))
    save(BANK,bank);return bank


def train_cmd(q):
    return [q.PY,"-uB",str(B/"training/size_train.py"),"prompt-task","--raw-task",TASK,"--length","256",
            "--prompt-recipe","cspd-adamw","--steps","50000","--save-every","100","--output",str(JOB)]


def execute():
    import size_experiment_queue as q
    DIR.mkdir(exist_ok=True,parents=True)
    q.status("cabinet_cohort",task=TASK,target=192)
    bank=screen()
    def evaluate(key,weight,panel=1):
        result=q.evaluate(key+q.CABINET_PROTOCOL,weight,"A","formal")
        folder=q.EVALUATION/(key+q.CABINET_PROTOCOL)/"formal/A"
        wins=0
        for seed in bank["seeds"]:
            a=read(folder/f"seed-{seed}/initial.json");r=read(folder/f"seed-{seed}/result.json")
            if (a["task"]!=TASK or a["limit"]!=700 or a["checkpoint"]!=str(weight) or a["seed"]!=seed or r["seed"]!=seed or
                a["goal"]!=bank["by_seed"][str(seed)]["text"] or r["language_protocol"]!=bank["sha256"]
                or a.get("noise_panel",1)!=panel or r.get("noise_panel",1)!=panel
                or r["interventions"] or not isinstance(r["native_success"],bool)):raise ValueError(seed)
            wins+=r["native_success"]
        if result["n"]!=192 or result["success"]!=wins:raise ValueError(key)
        return wins
    from size_panel_scores import grouped_scores
    scores=[]
    scores.append(dict(model="base",n=192,success=evaluate("cabinet-base",q.BASE)))
    save(DIR/"results.json",dict(rows=scores,summary=grouped_scores(scores),sha256=bank["sha256"]))
    q.status("cabinet_training",task=TASK,target=50000,directory=str(JOB))
    if not (JOB/"checkpoints/global_step_50000/size_complete.json").exists():
        with (DIR/"training.log").open("ab") as log:subprocess.run(train_cmd(q),cwd=B,stdout=log,stderr=subprocess.STDOUT,check=True)
    q.select_by_loss(JOB,50000)
    available={r["step"]:r for r in read(JOB/"selected-by-loss.json")["candidates"] if (Path(r["checkpoint"])/"size_prompt.pt").is_file()}
    others=set(available)-{50000};best=min(others,key=lambda s:(available[s]["mean_loss_500"],s))
    early=min(others-{best},key=lambda s:(abs(s-45000),s))
    for step in (50000,best,early):
        scores.append(dict(model="256-adamw",step=step,n=192,
                           success=evaluate(f"cabinet-256-adamw-{step}",Path(available[step]["checkpoint"]))))
        save(DIR/"results.json",dict(rows=scores,summary=grouped_scores(scores),sha256=bank["sha256"]))


def run(q):
    subprocess.run([q.PY,"-uB",__file__,"run"],cwd=B,check=True)


if __name__=="__main__":
    if sys.argv[1]=="screen":screen_worker(list(map(int,sys.argv[2:])))
    else:execute()
