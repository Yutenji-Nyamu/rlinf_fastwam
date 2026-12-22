"""Compare a completed rolling A snapshot against the observations/noise in probe150."""
from pathlib import Path
code=(Path(__file__).resolve().parent/'probe150.py').read_text()
code=code.split("if __name__==")[0]
old="else:cp=cp.parents[2]/'gar143-one/checkpoints/global_step_48000'"
assert code.count(old)==1
code=code.replace(old,"""else:
        from hashlib import sha256
        folder=cp.parents[2]/'gar149a-one/checkpoints'
        cp=max((f for f in folder.glob('global_step_*') if (f/'size_complete.json').exists()),
               key=lambda f:int(f.name.split('_')[-1]))
        version=dict(run='gar149a-one',step=int(cp.name.split('_')[-1]),
                     receipt=sha256((cp/'size_complete.json').read_bytes()).hexdigest())
        print('Snapshot',version,flush=True)""")
code=code.replace("kind+'150.json'","'partial151.json'").replace('dict(model=kind,rows=cases,medians=stat)','dict(model=version,rows=cases,medians=stat)')
exec(compile(code+"\nprobe(False,True)\n",'rolling-snapshot','exec'))
