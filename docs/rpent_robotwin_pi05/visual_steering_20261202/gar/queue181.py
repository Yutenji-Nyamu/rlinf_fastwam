"""One task at a time, shared same-task worklist, atomic per-seed receipts. Run from multi181."""
import sys, os, fcntl, json, time, subprocess, shutil, socket, traceback, statistics, signal
from pathlib import Path
D=Path(__file__).resolve().parent
O=D.parents[4]/"ops"
sys.path.insert(0,str(O))
from size_runtime import AP, setting, environment
from size_official_cohort import save, read, digest
from screen181 import freeze
R=O.parent/"rpent"
tm=lambda:time.strftime("%m-%d %H:%M:%S")
def record(**fields):
    doc=dict(timestamp=time.time(),local=tm(),**fields)
    save(D/"current.json",doc)
    with (D/"history.jsonl").open("a") as f:f.write(json.dumps(doc)+"\n")

def resources():
    rows=subprocess.check_output(["nvidia-smi","-i","5,6","--query-gpu=index,memory.used,utilization.gpu","--format=csv,noheader,nounits"],timeout=45).decode().splitlines()
    ram=int(next(s.split()[1]for s in Path("/proc/meminfo").read_text().splitlines() if s.startswith("MemAvailable:")))/2**20
    return dict(gpu=[list(map(int,r.split(",")))for r in rows],free_host_GiB=round(ram,1),free_data_GiB=round(shutil.disk_usage(D).free/2**30,1))

def owns(path,marker):
    if not path.exists():return False
    pid=int(path.read_text())
    f=Path(f"/proc/{pid}/cmdline")
    try:return f.stat().st_uid==os.getuid() and marker in f.read_bytes().decode(errors="ignore").split("\0")
    except OSError:return False

def service(card):
 import socket
 port=58310+card
 with socket.socket()as sock:sock.bind(('127.0.0.1',port))
 assert int(subprocess.check_output(['nvidia-smi','-i',str(card),'--query-gpu=memory.used','--format=csv,noheader,nounits']))<512
 x=environment(card)
 for k in ['--pi05-python','--pi05-rlinf-repo','--vla-model-path']:
  print(k,Path(setting(k)).exists())
 with (D/f'net{card}.log').open('ab')as log:
  pr=subprocess.Popen([setting('--pi05-python'),'-Bu',str(O/'cabinet_policy73.py'),'serve','normal','--model-path',setting('--vla-model-path'),'--rlinf-repo',setting('--pi05-rlinf-repo'),'--max-batch','16','--wait-ms','30','--port',str(port),'--metrics',str(D/f'metrics{card}.jsonl')],cwd=R,env=x,stdout=log,stderr=log,stdin=subprocess.DEVNULL,start_new_session=True)
 (D/f'net{card}.pid').write_text(str(pr.pid));print(tm(),pr.pid)

def serving(card):
    if not owns(D/f"net{card}.pid",str(O/"cabinet_policy73.py")):return False
    try:
        with socket.create_connection(("127.0.0.1",58310+card),2):return True
    except OSError:return False

def ensure(card):
    if not owns(D/f"net{card}.pid",str(O/"cabinet_policy73.py")):service(card)
    for _ in range(180):
        if serving(card):return
        if not owns(D/f"net{card}.pid",str(O/"cabinet_policy73.py")):break
        time.sleep(3)
    raise RuntimeError(f"service {card} unavailable")

def stopped():
    return (D/"pause").exists()
def available(card):
    if card==6 and not (D.parent/"round181order/capture6_done.json").is_file():return False
    return serving(card) or next(r[1]for r in resources()["gpu"] if r[0]==card)<512

def nscreen(folder):
    files=list((folder/"screen").glob("*.json"))
    return len(files),sum(read(p)["status"]=="passed" for p in files)
def collect(folder,bank):
    rows=[]
    for seed in bank["seeds"]:
        path=folder/"episodes"/f"seed-{seed}"
        if not (path/"result.json").exists():continue
        row=read(path/"result.json")
        assert row["seed"]==seed and row["sha256"]==bank["sha256"] and row["task"]==bank["task"]
        assert row["language"]==bank["by_seed"][str(seed)]["text"]
        assert (row["success"] or row["steps"]==row["limit"]) and 0<row["steps"]<=row["limit"]
        assert len(row["calls"])==(row["steps"]+49)//50
        assert all((path/file).stat().st_size>0 for file in ("rollout.npz","rgb.npz"))
        rows.append(row)
    return rows
def wave(folder,kind,jobs,per_card,bank=None):
    w=folder/(kind+"-"+str(time.time_ns()))
    save(w/"jobs.json",jobs);(w/"next").write_text("0")
    workers={};log={};added=set();t0=time.time()
    def add(card):
        ensure(card)
        x=environment(card);x["PYTHONPATH"]+=os.pathsep+str(O)
        x["PYTHONFAULTHANDLER"]="1"
        for i in range(min(per_card,len(jobs)-len(workers))):
            label=f"{card}-{i}"
            log[label]=w/(label+".log")
            with log[label].open("ab")as f:
                p=subprocess.Popen([AP,"-Bu",D/"screen181.py",folder,kind,w],cwd=R,env=x,stdout=f,stderr=f,stdin=subprocess.DEVNULL)
            workers[label]=p
            print(tm(),folder.name,kind,label,p.pid,flush=True)
            time.sleep(1.5)
        added.add(card)
        save(w/"pids.json",{k:v.pid for k,v in workers.items()})
    try:
        add(5)
        if len(jobs)>per_card and available(6):add(6)
        while True:
            active=[k for k,p in workers.items()if p.poll() is None]
            stat=resources()
            if kind=="eval":
                rows=collect(folder,bank)
                counts=dict(done=len(rows),passed=sum(r["success"]for r in rows))
            else:
                checked,passed=nscreen(folder)
                counts=dict(done=checked,passed=passed)
                if passed>=192 and freeze(folder):(w/"stop").touch()
            record(task=folder.name,phase=kind,wave=w.name,lanes=len(active),elapsed=round(time.time()-t0),**counts,**stat)
            if not active:break
            if stat["free_data_GiB"]<22 or stat["free_host_GiB"]<70:(w/"stop").touch()
            if any(r[1]>78500 for r in stat["gpu"]if r[0]in added):
                (w/"stop").touch()
            if not (w/"stop").exists() and not stopped() and 6 not in added and len(jobs)-int((w/"next").read_text() or 0)>per_card and available(6):add(6)
            for k in active:
                p=workers[k]
                if time.time()-log[k].stat().st_mtime>1200:
                    print(tm(),"stalled",k,p.pid,flush=True)
                    p.terminate()
                    try:p.wait(20)
                    except subprocess.TimeoutExpired:p.kill()
            time.sleep(12)
    finally:
        (w/"stop").touch()
        for p in workers.values():p.wait()
        save(w/"exit.json",{k:p.returncode for k,p in workers.items()})

def run(folder):
    begin=time.time()
    training=read(folder/"training.json")
    seeds=[x["seed"]for x in training]
    todo=seeds+list(range(max(seeds)+1,max(seeds)+1+8000))
    if not (folder/"bank.json").is_file():
        while not freeze(folder):
            if stopped():return
            space()
            done,ok=nscreen(folder)
            jobs=[s for s in todo if not (folder/"screen"/f"{s}.json").exists()]
            if not jobs:raise RuntimeError("no 192 valid seeds within scan budget")
            wave(folder,"screen",jobs[:max(200, min(2000,round(1.3*(192-min(ok,191))*(done+65)/(ok+50))))],8)
            if not (folder/"screen"/f"{jobs[0]}.json").exists() and not (folder/"bank.json").exists():
                bad=folder/f"missing-{jobs[0]}.txt"
                with bad.open("a") as f:f.write("x")
                if len(bad.read_text())>=3:raise RuntimeError("cannot screen "+str(jobs[0]))
    bank=read(folder/"bank.json")
    assert bank["task"]==folder.name and len(set(bank["seeds"]))==len(bank["seeds"])==192 and digest(bank["by_seed"])==bank["sha256"]
    cutoff=time.time()
    lost=0
    while True:
        if stopped():return
        rows=collect(folder,bank)
        seen={r["seed"]for r in rows}
        jobs=[s for s in bank["seeds"]if s not in seen]
        if not jobs:break
        space()
        wave(folder,"eval",jobs,12 if not lost else 8,bank)
        lost=lost+1 if len(collect(folder,bank))<=len(rows) else 0
        if lost>=3:raise RuntimeError("three rounds without progress")
    wins=[r["steps"] for r in rows if r["success"]]
    overlap=set(bank["training_scene_overlap"])
    summary=dict(task=folder.name,count=len(rows),wins=len(wins),step_median=statistics.median(wins) if wins else None,
        calls=sum(len(r["calls"]) for r in rows),sha256=bank["sha256"],seen=len(overlap),
        seen_wins=sum(r["success"]for r in rows if r["seed"]in overlap),screen_wall=cutoff-begin,
        eval_wall_including_pilot=time.time()-min(cutoff,min(r["started"]for r in rows)),finished=time.time())
    save(folder/"summary.json",summary)
    record(phase="complete",**summary)

def space():
    while not stopped():
        stat=resources()
        if stat["free_data_GiB"]>=30 and stat["free_host_GiB"]>=100 and available(5):return
        record(phase="wait_for_resources",**stat);time.sleep(45)
    raise SystemExit(0)

def main():
    lock=(D/"serial.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (D/"queue.pid").write_text(str(os.getpid()))
    order=read(D/"order.json")
    assert len(set(order))==len(order)==50
    while any(owns(p,str(D/"worker181.py"))for p in D.glob("a?.pid")):
        record(phase="pilot",task=order[0],done=len(list((D/"bench5").glob("*/result.json"))),**resources());time.sleep(10)
    first=D/"tasks"/order[0]
    for result in (D/"bench5").glob("*/result.json"):
        link=first/"episodes"/result.parent.name
        link.parent.mkdir(exist_ok=True)
        if not link.exists():link.symlink_to(os.path.relpath(result.parent,link.parent))
    for name in order:
        if stopped():break
        folder=D/"tasks"/name
        if (folder/"summary.json").is_file():continue
        if name=="handover_block":
            while owns(D/"screenhand.pid",str(D/"screen181.py")):time.sleep(5)
        try:
            run(folder)
        except Exception:
            traceback.print_exc()
            record(phase="incomplete",task=name,error=traceback.format_exc()[-640:])
            break
    for card in (5,6):
        file=D/f"net{card}.pid"
        if owns(file,str(O/"cabinet_policy73.py")):os.kill(int(file.read_text()),signal.SIGTERM)
    results=[read(D/"tasks"/s/"summary.json")for s in order if (D/"tasks"/s/"summary.json").exists()]
    save(D/"results.json",results)
    if len(results)==50:record(phase="finished",tasks=50,episodes=9600)
    elif stopped():record(phase="paused",tasks=len(results))

if __name__=="__main__":main()
