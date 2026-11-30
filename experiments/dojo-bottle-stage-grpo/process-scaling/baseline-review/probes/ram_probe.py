"""CPU-only measurements of a real Dojo observation crossing a worker boundary."""
import os
import json
import time
import io
import statistics
from collections import Counter
from pathlib import Path
from multiprocessing import get_context, shared_memory
from multiprocessing.connection import Listener, Client
import tempfile
import numpy as np

def value(mem,key):
    return round(mem.get(key,0)/1048576,2)

def ram_snapshot():
    mem={k:int(v.split()[0]) for line in Path("/proc/meminfo").read_text().splitlines() for k,v in [line.split(":")]}
    result={k:value(mem,k) for k in ("MemTotal","MemAvailable","Cached","Buffers","Shmem","SwapTotal","SwapFree","AnonPages","SReclaimable")}
    groups={}
    for p in Path("/proc").glob("[0-9]*"):
        try:
            if p.stat().st_uid!=os.getuid():continue
            name=(p/"comm").read_text().strip()
            cmd=(p/"cmdline").read_bytes().replace(b"\x00",b" ").decode(errors="replace")
            if name.startswith("dojo-native") or "trial_entry.py" in cmd or "native_entry.py" in cmd: role="simulator"
            elif "ray::EmbodiedFSDPActor" in name or "ray::EmbodiedFS" in name:role="actor"
            elif "ray::MultiStepR" in name:role="rollout"
            elif "policy_ab.py" in cmd:role="test_policy"
            elif "ray::Env" in name or "ray::EmbodiedEn" in name:role="environment_worker"
            else:continue
            stats={}
            for ln in (p/"smaps_rollup").read_text().splitlines()[1:]:
                key,_,vs=ln.partition(":")
                if key in ("Pss","Rss","Swap","Private_Dirty"):stats[key]=int(vs.split()[0])
            g=groups.setdefault(role,Counter());g.update(stats);g["processes"]+=1
        except (OSError,ValueError):continue
    result["ours"]={k:{key:(n if key=="processes" else round(n/1048576,2)) for key,n in v.items()} for k,v in groups.items()}
    for kind in ("cpu","memory","io"):
        f=Path("/proc/pressure")/kind
        if f.is_file():result["pressure_"+kind]=f.read_text().splitlines()
    s=os.statvfs("/dev/shm")
    result["shm_available_gib"]=round(s.f_bavail*s.f_frsize/2**30,2)
    result["time"]=time.time()
    return result

def server(address,arrays,shm,offsets):
    with Listener(address,family="AF_UNIX",authkey=b"dojo-bench") as endpoint:
        with endpoint.accept() as conn:
            while True:
                mode=conn.recv()
                if mode=="stop":break
                if mode=="pipe":conn.send(arrays)
                else:
                    for key,a in arrays.items():
                        ref=np.ndarray(a.shape,dtype=a.dtype,buffer=shm.buf,offset=offsets[key])
                        np.copyto(ref,a)
                    conn.send(True)

def run():
    formal=Path.home()/"deployment-20261129/bottle-stage-shards56"
    sample=formal/"native-g5-p0/initial-observation.npz"
    if not sample.exists():
        sample=next((formal.parent/"dojo-thread-study56/g5-threads32").glob("worker-eval-p*/initial-observation.npz"))
    with np.load(sample,allow_pickle=False) as f:
        arrays={k:np.ascontiguousarray(f[k]) for k in ("main_images","wrist_images","states")}
    offsets={};n=0
    for k,a in arrays.items():offsets[k]=n;n+=a.nbytes
    shm=shared_memory.SharedMemory(create=True,size=n)
    samples={"pipe":[],"shm":[]};correct={}
    try:
        with tempfile.TemporaryDirectory() as tmp:
            address=str(Path(tmp)/"sock")
            proc=get_context("fork").Process(target=server,args=(address,arrays,shm,offsets))
            proc.start()
            try:
                for _ in range(200):
                    try:
                        conn=Client(address,family="AF_UNIX",authkey=b"dojo-bench");break
                    except (ConnectionRefusedError,FileNotFoundError): time.sleep(.01)
                with conn:
                    for i in range(26):
                        for mode in (("pipe","shm") if i%2==0 else ("shm","pipe")):
                            start=time.perf_counter();conn.send(mode);reply=conn.recv()
                            if mode=="shm":
                                reply={k:np.ndarray(a.shape,dtype=a.dtype,buffer=shm.buf,offset=offsets[k]).copy() for k,a in arrays.items()}
                            elapsed=time.perf_counter()-start
                            if i>=2:samples[mode].append(1000*elapsed)
                            if i==0:correct[mode]=all(np.array_equal(a,reply[k]) for k,a in arrays.items())
                    conn.send("stop")
                proc.join(5)
            finally:
                if proc.is_alive():proc.terminate();proc.join()
    finally:shm.close();shm.unlink()
    return dict(scope="One eight-lane native worker. Receive an owned NumPy copy in both methods.",nbytes=n,shape={k:list(a.shape) for k,a in arrays.items()},correct=correct,
                ms={k:dict(median=statistics.median(v),p90=float(np.percentile(v,90)),n=len(v)) for k,v in samples.items()},snapshot=ram_snapshot())
if __name__=="__main__":
    import sys
    print(json.dumps(ram_snapshot() if "snapshot" in sys.argv[1:] else run()))
