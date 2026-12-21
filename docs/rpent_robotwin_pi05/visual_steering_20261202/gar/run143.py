"""GAR 108. The 12 updates of the probe and the formal job both start at the autonomous parent."""
import json, os, subprocess, sys, time
from pathlib import Path
from gar_priority117 import B, ENV, OPS, PY, STATE, read, save, status

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
TRAIN=ROOT/'train143/train142.py'
EVAL=ROOT/'eval143/eval142.py'
OLD=ROOT/'queue142'
OUT=ROOT/'one-selection143'
PARENT=Path(read(ROOT/'finished.json')['raw'])
JOB=PARENT.parents[2]/'gar143-one'


def stage(name,**kwargs):
    print(time.ctime(),name,kwargs,flush=True)
    status('gar143_'+name,task='put_object_cabinet',cards=[5,6],resume=10000,**kwargs)


def run():
    from queue142 import candidates
    assert ENV['CUDA_VISIBLE_DEVICES']=='5,6' and PARENT.name=='global_step_50000'
    env=dict(ENV,PYTHONPATH=os.pathsep.join(map(str,[TRAIN.parent,B/'training',B/'rlinf',OPS])),
             HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    def train(mode):
        e=dict(env)
        if mode=='check':e['CUDA_VISIBLE_DEVICES']=''
        subprocess.run([PY,'-Bu',str(TRAIN),mode],env=e,cwd=B,check=True)
    train('check')
    rows=read(TRAIN.parent/'mix143.json')['all']
    assert len(rows)==108 and sum(r['spans'][0][1]-r['spans'][0][0] for r in rows)==20068
    stage('probe',examples=108)
    train('probe')
    receipt=read(TRAIN.parent/'passed143.json')
    assert len(receipt['rows'])==2 and all(r['added']>0 for r in receipt['rows'])
    stage('training',phase='one',directory=str(JOB),target=50000,examples=108,starts=20068)
    train('run')
    paths=candidates(JOB)
    assert all(p.resolve().is_relative_to(JOB.resolve()) for p in paths)
    stage('evaluation',phase='one',candidates=[int(p.name[12:]) for p in paths],
          modes=['auto','reactive',1,2,3,4,'legacy_at_50k'],groups=19)
    subprocess.run([PY,'-Bu',str(EVAL),'select','--ops',str(OPS),'--output',str(OUT),*map(str,paths)],
                   cwd=B,env=ENV,check=True)
    report=read(OUT/'overall.json')
    assert report['episodes']==3648 and report['groups']==19
    save(HERE/'done.json',dict(time=time.time(),report=report,selected=read(OUT/'selected.json')))
