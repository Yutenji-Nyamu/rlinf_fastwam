"""Small temporary rotation fixtures. No models, running training folders or queue writes."""
import tempfile
from pathlib import Path
from unittest.mock import patch
import json
import numpy as np
from train142 import prepare,JOB
from train142_data import Windows
import gar_storage118 as storage


def run():
    _,cfg=prepare('probe')
    parent=cfg.actor.gar_parent
    keep=list(cfg.actor.gar_keep)
    data=json.loads(Path(cfg.actor.mix142).read_bytes())
    roots={r['root']:None for r in data['all']}
    windows=Windows(data,roots,cfg.actor.seed,0,50000)
    # Sampling position is global; rebuilding at any completed step adds exactly step * 32.
    count=0
    for step in (500,30000,45000,49500):
        next_run=Windows(data,roots,cfg.actor.seed,step,50000)
        for i in range(32*10):
            assert windows.locate(step*32+i)==next_run.locate(i)
            count+=1
    cases=[]
    with patch.object(storage,'GUIDED',JOB),patch.object(storage,'EVERY',1000000):
        for best in (22500,45000,50000):
            with tempfile.TemporaryDirectory() as tmp:
                job=Path(tmp).resolve()/JOB
                for step in range(500,50001,500):
                    path=storage.path(job,step)
                    for name in (storage.WEIGHTS,*storage.SHARDS):
                        file=path/name
                        file.parent.mkdir(parents=True,exist_ok=True)
                        file.write_bytes(b'test')
                    (path/storage.FULL).write_text(json.dumps(dict(stage=JOB,step=step)))
                    (path/storage.POLICY).write_text(json.dumps(dict(kind='full',step=step,gar_guided=True)))
                    loss=0. if step==best else 1+abs(step-22000)
                    record=storage.commit(job,step,loss,keep,parent)
                    assert record['full']==[step] and not record['pending']
                    assert len(list((job/'checkpoints').glob('*/size_complete.json')))==1
                selected=storage.candidates(job)
                assert selected==[50000,best if best==22500 else 22000,45000]
                assert set(record['inference'])==set([30000,45000,selected[1]])
                cases.append(dict(best=best,evaluation=selected,inference=record['inference']))
    print('RESUME142',json.dumps(dict(rotations=300,draws=count,cases=cases)),flush=True)


if __name__=='__main__':
    run()
