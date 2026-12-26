"""Freeze the first 192 expert-valid layouts in predetermined order, before policy evaluation."""
import hashlib, importlib, json, random, zipfile, time, sys, traceback, os, fcntl
from pathlib import Path
from size_official_cohort import UPSTREAM, read, save, valid_training_language, digest, native_configuration
D=Path(__file__).resolve().parent

def language(source):
    with zipfile.ZipFile(source["native_archive"]) as z:
        prefix="aloha-agilex_clean_50/"
        seeds=list(map(int,z.read(prefix+"seed.txt").split()))
        info=json.loads(z.read(prefix+"scene_info.json"))
    rows=sorted(map(json.loads,(Path(source["canonical_root"])/"meta/episodes.jsonl").read_text().splitlines()),key=lambda r:r["episode_index"])
    assert len(set(seeds))==len(seeds)==50 and [r["episode_index"] for r in rows]==list(range(50))
    return [dict(seed=seeds[i],episode=i,params=info[f"episode_{i}"]["info"],text=r["tasks"][0],frames=r["length"]) for i,r in enumerate(rows)]

def choose(task,seed,training,params):
    same=[r for r in training if r["params"]==params]
    if not same:
        ok=valid_training_language(params,dict(generator=str(UPSTREAM/"description/utils/generate_episode_instructions.py"),
            templates=str(UPSTREAM/f"description/task_instruction/{task}.json"),training=dict(sentences=[r["text"]for r in training])))
        same=[r for r in training if r["text"] in ok]
    return random.Random(f"{task}192/{seed}").choice(same) if same else None

def snap(task):
    return [[e.name,*map(float,e.pose.p)] for e in task.scene.entities if e.name]

def check(name,training,seed,cls,cfg,sha):
    from robotwin.envs.utils.create_actor import UnStableError
    task=cls()
    rec=dict(seed=seed,status="expert_failed")
    try:
        t=time.time()
        task.setup_demo(now_ep_num=seed,seed=seed,is_test=True,**cfg)
        layout=snap(task)
        params=task.play_once()["info"]
        rec["expert"]=dict(play_once=True,plan_success=bool(task.plan_success),check_success=bool(task.check_success()))
        if all(rec["expert"].values()):
            match=choose(name,seed,training,params)
            if match is None:rec.update(status="no_matching_training_sentence")
            else:rec.update(status="passed",text=match["text"],training_episode=match["episode"],layout=layout,
                            episode_info=params,vector_sha256=sha)
    except UnStableError:
        rec.update(status="scene_unstable")
    except AssertionError as ex:
        if str(ex)!="target_pose cannot be None for move action.":raise
        rec.update(reason="unreachable_target")
    finally:
        if hasattr(task,"scene"):task.close_env(clear_cache=True)
    return dict(rec,seconds=time.time()-t)

def freeze(folder):
    training=read(folder/"training.json")
    seeds=[r["seed"] for r in training]
    passed={};reject=[];hashes=set()
    for i in range(50000):
        s=seeds[i] if i<50 else max(seeds)+1+i-50
        p=folder/"screen"/f"{s}.json"
        if not p.exists():return None
        r=read(p)
        assert r["seed"]==s
        if r["status"]=="passed":
            assert r["text"] in {x["text"] for x in training} and all(r["expert"].values())
            passed[str(s)]={k:r[k] for k in ("text","training_episode","layout","episode_info","expert")}
            hashes.add(r["vector_sha256"])
            if len(passed)==192:
                assert len(hashes)==1
                bank=dict(task=folder.name,protocol="origin192-v181",seeds=list(map(int,passed)),by_seed=passed,training_seeds=seeds,
                          training_scene_overlap=[j for j in seeds if str(j) in passed],runtime_sources=dict(vector_env=hashes.pop()),
                          rejected=reject,sha256=digest(passed))
                save(folder/"bank.json",bank)
                return bank
        else:
            assert r["status"] in ("expert_failed","scene_unstable","no_matching_training_sentence")
            reject.append(dict(seed=s,status=r["status"]))
    raise RuntimeError("Exhausted ordered candidates")

def claims(folder,kind,wave):
    work=read(wave/"jobs.json")
    while True:
        if (D/"pause").exists() or (wave/"stop").exists():return
        with (wave/"next").open("r+") as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            i=int(f.read())
            if i>=len(work):return
            f.seek(0);f.write(str(i+1));f.truncate();f.flush()
        print("claim",kind,i,work[i],time.time(),flush=True)
        yield work[i]

def main(folder,kind,wave):
    import resource
    lo,hi=resource.getrlimit(resource.RLIMIT_NOFILE)
    if lo<8192:resource.setrlimit(resource.RLIMIT_NOFILE,(8192 if hi<0 else min(8192,hi),hi))
    todo=claims(folder,kind,wave)
    scope=read(Path(os.environ['RLINF_OPENDW_GPU_SCOPE_MANIFEST']))
    assert str(scope['physical_gpu'])==os.environ['CUDA_VISIBLE_DEVICES'] and scope['marker_path']==os.environ['LD_PRELOAD']
    if kind=="eval":
        from worker181 import rollout
        rollout(folder/"bank.json",folder/"episodes",todo)
        return
    from robotwin.envs import vector_env
    name=folder.name
    cls=getattr(importlib.import_module("robotwin.envs."+name),name)
    cfg=native_configuration(name)
    sha=hashlib.sha256(Path(vector_env.__file__).read_bytes()).hexdigest()
    training=read(folder/"training.json")
    for s in todo:
        out=folder/"screen"/f"{s}.json"
        if out.exists():continue
        row=check(name,training,s,cls,cfg,sha)
        save(out,row)
        print("screen",s,row["status"],row["seconds"],flush=True)

def supervise():
    # Native renderer teardown may crash after a completed episode. Keep each
    # lane fed. Unfinished claims are picked up by the next ordered pass.
    import subprocess,signal,resource
    resource.setrlimit(resource.RLIMIT_CORE,(0,resource.getrlimit(resource.RLIMIT_CORE)[1]))
    wave=Path(sys.argv[3])
    count=len(read(wave/"jobs.json"))
    bad=0
    def stop(*args):
        if child.poll() is None:
            child.kill()
            child.wait()
        raise SystemExit(143)
    while not (wave/"stop").exists() and not (D/"pause").exists():
        if int((wave/"next").read_text() or "0")>=count:break
        child=subprocess.Popen([sys.executable,"-Bu",*sys.argv,"--child"])
        signal.signal(signal.SIGTERM,stop)
        rc=child.wait()
        if not rc:return
        print("child exit",child.pid,rc,time.time(),flush=True)
        if rc not in (-11,-6,-7):raise SystemExit(1)
        bad+=1
        if bad>=12:raise SystemExit(1)
        time.sleep(2)

if __name__=="__main__":
    if len(sys.argv)==4:
        supervise()
        raise SystemExit(0)
    try:
        main(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
        sys.stdout.flush();os._exit(0)
    except BaseException:
        traceback.print_exc();sys.stderr.flush();os._exit(1)
