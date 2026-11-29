"""One 32-lane measurement between four and eight workers, if measured capacity allows."""
import json, time
from pathlib import Path
from scaling_trial import ROOT, child, finish, save

def widths_for(n):
    from native_shards import widths_for as native_widths
    return native_widths(32,n)

def measure_if_feasible(cfg,script):
    gpu=cfg["gpu"];run=ROOT/f"gpu{gpu}"
    cp=run/"workers8/capacity.json"
    if not cp.exists():return
    levels=json.loads(cp.read_text())
    actual=levels[-1]
    count=actual["ready"]
    if count<5 or count==8:return
    mem4=json.loads((run/"eight-memory.json").read_text())["four"]
    # The four ready four-lane workers measure the fixed cost. Account for additional scenes at fixed process count.
    increment=max(0,(mem4-levels[0]["device_MiB"])/4)
    choices=[n for n in (6,5) if n<=count and actual["base_MiB"]+n*actual["mean_worker_MiB"]+(8-n)*increment+2048<actual["total_MiB"]]
    if not choices:return
    n=choices[0];widths=widths_for(n);base=run/f"workers{n}"
    base.mkdir()
    (base/"active-renderer.json").write_bytes((Path(cfg["output"]).parent/"active-renderer.json").read_bytes())
    start=time.time();save(base/"started.json",dict(time=start))
    workers=[]
    try:
        for i,w in enumerate(widths):
            box=base/f"part{i}";box.mkdir()
            save(box/"spec.json",dict(processes=n,index=i,widths=widths,horizon=200))
            workers.append(child(dict(cfg,bottle_geometry=False),script,box,w,i,box/"unused.sock",dict(DOJO_SCALING_CHILD="1",ROBODOJO_RUN_ID=f"scale_g{gpu}_w{n}_p{i}"),60200))
        while time.time()-start<600 and (ROOT/"armed").exists():
            if all((base/f"part{i}/result.json").exists() for i in range(n)):break
            if any(p.poll() is not None and not (base/f"part{i}/result.json").exists() for i,p in enumerate(workers)):break
            time.sleep(.5)
    finally:
        finish(workers)
        save(base/"case.json",dict(start=start,end=time.time(),reports=sum((base/f"part{i}/result.json").exists() for i in range(n)),exits=[p.returncode for p in workers],widths=widths))
