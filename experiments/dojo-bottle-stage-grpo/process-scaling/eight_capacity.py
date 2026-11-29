"""Try real four-lane Isaac workers when extrapolation predicts eight may exceed VRAM."""
from pathlib import Path
import json, time
from scaling_trial import ROOT, child, finish, save

def board(gpu, after):
    deadline=time.monotonic()+15
    while time.monotonic()<deadline:
        with (ROOT/"vram.jsonl").open("rb") as stream:
            stream.seek(max(0,stream.seek(0,2)-32000))
            for line in reversed(stream.read().splitlines()):
                if line.startswith(b'{') and line.endswith(b'}'):
                    sample=json.loads(line)
                    if sample["time"]>=after and str(gpu) in sample["cards"]:
                        return sample["cards"][str(gpu)][:2]
                    break
        time.sleep(.3)
    raise RuntimeError("No fresh whole-board measurement for capacity test")

def probe(cfg,script):
    gpu=cfg["gpu"];run=ROOT/f"gpu{gpu}";base=run/"workers8"
    if base.exists() or not (run/"eight-memory.json").exists():
        return
    base.mkdir()
    (base/"active-renderer.json").write_bytes((Path(cfg["output"]).parent/"active-renderer.json").read_bytes())
    start=time.time()
    save(base/"started.json",dict(time=start))
    workers=[];levels=[]
    try:
        initial,total=board(gpu,start)
        target=4
        while len(workers)<8 and (ROOT/"armed").exists():
            for i in range(len(workers),target):
                box=base/f"part{i}";box.mkdir()
                save(box/"spec.json",dict(processes=8,index=i,horizon=200))
                workers.append(child(dict(cfg,bottle_geometry=False),script,box,4,i,box/"unused.sock",
                               dict(DOJO_SCALING_CHILD="1",ROBODOJO_RUN_ID=f"scale_capacity_g{gpu}_p{i}"),60200))
            deadline=time.monotonic()+360
            while not all((base/f"part{i}/q0.ready").exists() for i in range(target)):
                if any(p.poll() is not None for p in workers) or time.monotonic()>deadline:
                    return
                if not (ROOT/"armed").exists():return
                time.sleep(.5)
            used,total=board(gpu,time.time())
            per=(used-initial)/len(workers)
            free=total-used
            remaining=int(max(0,free-2048)//max(1,per))
            levels.append(dict(ready=len(workers),device_MiB=used,base_MiB=initial,total_MiB=total,mean_worker_MiB=round(per),projected_eight_MiB=round(initial+8*per)))
            save(base/"capacity.json",levels)
            if target==8:break
            if remaining==0: return
            target=min(8,len(workers)+remaining)
        while time.time()-start<850 and (ROOT/"armed").exists():
            if all((base/f"part{i}/result.json").exists() for i in range(8)):break
            if any(p.poll() is not None and not (base/f"part{i}/result.json").exists() for i,p in enumerate(workers)):break
            time.sleep(.5)
    finally:
        finish(workers)
        save(base/"case.json",dict(start=start,end=time.time(),reports=sum((base/f"part{i}/result.json").is_file() for i in range(8)),exits=[p.returncode for p in workers],ready_levels=levels))
