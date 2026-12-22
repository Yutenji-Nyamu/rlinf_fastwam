"""Pinned 48k control, two independent B32 x 50k fits and two paired 19-condition matrices."""
from pathlib import Path
import os,sys,time,hashlib,subprocess
from gar_priority117 import B,ENV,OPS,PY,STATE,read,save,status
H=Path(__file__).resolve().parent
G=H.parent
sys.path[:0]=[str(G/'queue142'),str(G/'apply141')]
from queue142 import candidates
JOBS=Path(read(G/'finished.json')['raw']).parents[2]
EVAL=G/'eval148/eval142.py'

def train(arm,mode):
    trainer=G/f'train149{arm}/train142.py'
    env=dict(ENV,PYTHONPATH=os.pathsep.join(map(str,[trainer.parent,B/'training',B/'rlinf',OPS])),
             HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    subprocess.run([PY,'-Bu',trainer,mode],env=env,cwd=B,check=True)

def matrix(arm,paths,mode):
    key=f'gar149{arm}-one'
    assert mode=='plan' or all(p.parents[1].name==key and p.resolve()==p for p in paths)
    subprocess.run([PY,'-Bu',G/'eval149/eval142.py',mode,'--ops',OPS,'--output',G/f'one-selection149{arm}',*paths],
                   cwd=B,env=ENV,check=True)

def validate():
    spec=read(H/'ready149.json')
    assert ENV['CUDA_VISIBLE_DEVICES']=='5,6' and list(spec)==['a','b']
    for arm,e in spec.items():
        assert e['job']==f'gar149{arm}-one' and not (JOBS/e['job']).exists()
        for k,v in e['files'].items():
            assert hashlib.sha256((G/f'train149{arm}'/k).read_bytes()).hexdigest()==v
    assert Path(spec['a']['parent']).name=='global_step_50000'
    assert Path(spec['b']['parent'])==JOBS/'gar143-one/checkpoints/global_step_48000'
    assert not any((G/f'one-selection149{x}').exists() for x in ('front','a','b'))
    for f in (G/'eval148').iterdir():
        if f.suffix not in ('.py','.npz','.json'):continue
        data=f.read_bytes()
        if f.name=='eval142.py':
            src=data.decode()
            assert src.count(".name!='gar143-one'")==1
            data=src.replace(".name!='gar143-one'",".name not in ('gar149a-one','gar149b-one')").encode()
        dst=G/'eval149'/f.name
        dst.parent.mkdir(exist_ok=True)
        if not dst.exists():dst.write_bytes(data)
        assert dst.read_bytes()==data
    subprocess.run([PY,'-Bu',H/'front149.py','check'],cwd=B,env=ENV,check=True)
    matrix('a',candidates(JOBS/'gar143-one'),'plan')
    print('READY149',time.ctime(),flush=True)

def sequence(step):
    spec=read(H/'ready149.json')
    def stage(what,**kw):
        print('STAGE149',time.ctime(),what,kw,flush=True)
        status('gar149_'+what,task='put_object_cabinet',cards=[5,6],resume=step,**kw)
    stage('front',checkpoint=48000,groups=1,mode='reactive',episodes=192)
    subprocess.run([PY,'-Bu',H/'front149.py','start'],cwd=B,env=ENV,check=True)
    assert read(G/'one-selection149front/overall.json')['n']==192
    for arm,e in spec.items():
        d=G/f'train149{arm}'
        job=JOBS/e['job']
        stage('probe_'+arm,parent=e['parent'],target=12)
        train(arm,'probe')
        ok=read(d/'passed143.json')
        assert len(ok['rows'])==2 and all(r['added']>0 for r in ok['rows'])
        assert read(Path(ok['job'])/'recipe.json')['parent']==e['parent']
        stage('train_'+arm,target=50000,directory=str(job),parent=e['parent'],starts=20080)
        train(arm,'run')
        paths=candidates(job)
        stage('eval_'+arm,groups=19,candidates=[int(p.name[12:]) for p in paths],episodes=3648)
        matrix(arm,paths,'select')
        report=read(G/f'one-selection149{arm}/overall.json')
        assert (report['groups'],report['episodes'])==(19,3648)
        save(G/'handoff149'/f'{arm}.json',dict(time=time.time(),report=report))
