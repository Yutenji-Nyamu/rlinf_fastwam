"""Resume A, keeping its recipe, dataset, driver and exact next 32-row batch."""
from pathlib import Path
import sys,os,json
M=Path(__file__).resolve().parent
sys.path.insert(0,str(M.parent/'train149a'))
import train142 as tr
from retry_data148 import metadata
prepare=tr.prepare
def patched(mode):
    job,cfg=prepare(mode)
    step=tr.READ(job/'retention118.json')['latest']
    assert job.name=='gar149a-one'and 0<step<50000 and step%500==0
    ck=job/'checkpoints'/f'global_step_{step}'
    assert tr.READ(ck/'size_complete.json')['step']==step
    cfg.runner.resume_dir=str(ck)
    if sys.argv[1]=='test':
        data=metadata(cfg)
        expected=[data.index(step*32+j)for j in range(64)]
        data.start=step*32
        assert [data.index(j)for j in range(64)]==expected
        print('resume',step,expected[:4],flush=True)
    return job,cfg
tr.prepare=patched
if sys.argv[1]=='test':patched('run')
else:tr.main('run')
