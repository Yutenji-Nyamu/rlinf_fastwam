"""Collect observations and contacts by exact CPU replay. Episode outcome is read only when scoring."""
import os,sys,json,contextlib,io,gc
from pathlib import Path
import numpy as np
from cabinet_preview75 import api
from contacts139 import restore_one

def roots(g):
    for speed,folder in [(1,g/'trial140'/'before'/'selection'),(10,g/'raw-selection')]:
        cfg=json.loads((folder/'selected.json').read_bytes())
        assert cfg['step']==50000
        yield speed,folder/'rollouts'/cfg['label']/'formal/A'

if __name__=='__main__':
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    jobs=[]
    for speed,folder in roots(Path(sys.argv[1])):
        for path in sorted(folder.glob('seed-*')):
            seed=int(path.name[5:])
            jobs.append((f'{speed}_{seed}',seed,path))
    sim=api()
    for key,seed,path in jobs[int(sys.argv[2])::int(sys.argv[3])]:
        with contextlib.redirect_stdout(io.StringIO()):
            r=restore_one(sim,path,seed)
        print('C141 '+json.dumps([key,r]),flush=True)
        gc.collect()
    os._exit(0)
