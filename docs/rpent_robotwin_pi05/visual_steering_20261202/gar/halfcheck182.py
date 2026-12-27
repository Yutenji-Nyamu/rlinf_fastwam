"""CPU preflight. Exercise both routes, panel membership and the actual boundary without a GPU handoff."""
import ast,json,os,sys,subprocess,time,tempfile,types,hashlib
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace as Box
import numpy as np
import armhalf182 as installer
import half182 as h

def check_launcher():
    raw=installer.prepare()
    tree=ast.parse(raw)
    for part in range(30):
        for phase in ('fill','run'):
            events=[]
            cfg=dict(__name__='__main__',sys=Box(argv=['train142.py',phase],executable='python'),
                subprocess=Box(run=lambda *a,**kw:events.append('mid')),os=os,HERE=installer.DECK,
                main=events.append, READ=lambda path:dict(part=part))
            exec(compile(ast.Module([tree.body[-1]],type_ignores=[]),'entry','exec'),cfg)
            assert events==(['mid',phase] if part==15 and phase=='fill' else [phase])
    assert installer.once(raw.decode(),installer.HOOK,'').encode()==(h.HOME/'launcher.before').read_bytes()
    q=dict(stage='gar182_prefill',mode='joint',part=15,batch=32,cards=[5,6],at=100000,to=106500)
    assert h.eligible(q,15,100000,100000)
    for k,v in zip(q,['gar182_train','single',14,64,[5],99500,200000]):
        assert not h.eligible(dict(q,**{k:v}),15,100000,100000)
    assert not h.eligible(q,15,99500,100000) and not h.eligible(q,15,100000,99500)

def execute(tmp):
    class Controller:
        def __init__(self,ep):calls.append('drawer')
        def plan(self,*_):return dict(channel=self.channel)
        def record(self,*_):pass
        def consider(self,r,p,z,a):return r,z,a
        def stop(self,x):return False
        def close(self):pass
    def choose(e,l,g,r,p,z,a):
        calls.append('other')
        return r,z,a,False
    class Client:
        def reset(self):self.calls=[];self.raw=[];self.elapsed=0
        def predict(self,p):
            self.calls.append('x');self.raw.append(np.zeros((160,14)))
            return {'action':self.raw[-1]}
    src=(h.A/'halfroll182.py').read_text()
    fun=next(n for n in ast.parse(src).body if isinstance(n,ast.FunctionDef) and n.name=='execute')
    scope=dict(time=time,np=np,patch=patch,os=os,hashlib=hashlib,json=json,trace=lambda ep:(ep.step,1),
        now=time.monotonic,plan_of=lambda *_:{},clean=lambda x:x,pack=lambda *_:{},
        camera_frame=lambda *_:({0:{'intrinsic_cv':0,'extrinsic_cv':0}},np.zeros(2)),CAM=[0],
        tasks=h.ev.TASKS,choose=choose,write=h.write)
    exec(compile(ast.Module([fun],type_ignores=[]),'halfroll','exec'),scope)
    with patch.dict(sys.modules,{'verify148':Box(Controller=Controller)}):
        for t in range(5):
            for mode in ['scores','autonomous']:
                calls=[]
                dest=tmp/mode/str(t)
                task=Box(eval_success=False,_update_render=None,take_action_cnt=0)
                def act(*a,**k):task.take_action_cnt+=1
                task.take_action=act
                ep=Box(t=t,step=0,limit=163,task=task,seed=123)
                shared=True if t and mode=='autonomous' else None
                scope['execute'](ep,5,shared,None,dest,dict(text='a'),dict(sha256='stub'),Client(),0,dict(revision='dry'))
                r=h.read(dest/'result.json')
                assert [v['end'] for v in r['calls']]==[160,163]
                assert calls==([] if mode=='autonomous' else ['drawer'] if t==0 else ['other']*2)
                assert len(r['events'])==2 and r['errors']==0

def verify():
    assert h.precheck()
    check_launcher()
    with tempfile.TemporaryDirectory(dir=h.HOME) as path:
        tmp=Path(path)
        execute(tmp)
        with patch.object(h,'ROWS',tmp/'panel.json'),patch.object(h,'STATUS',tmp/'status.json'):
            h.native(0)
            d=h.read(h.ROWS)[h.PANEL[0]['task']]['native']
            n=sum(r['success'] for r in d.values())
            for t,p in enumerate(h.PANEL):
                file=h.OFFICIAL/p['task']/'bank.json'
                with h.match(t,file):
                    b=h.ev.read(file)
                    assert b['seeds'][:48]==p['seeds'] and len(set(b['seeds']))==192
                    assert h.ev.digest(b['by_seed'])==p['sha256']
    import follow182 as follow
    r=follow.check('joint',False)
    assert (r['groups'],r['outputs'])==(778,3215)
    assert h.BASE.D==h.ev.D and (h.BASE.D/'pause').exists()
    assert all((h.NATIVE/k).read_bytes()==(h.ev.D/k).read_bytes() for k in ['screen181.py','worker181.py'])
    plan=dict(ok=True,entries=60,dispatch=10,full_banks=5,draws=240,native_drawer_success=n,
        follow_groups=r['groups'],follow_predictions=r['outputs'])
    h.write(h.HOME/'checked.json',plan)
    print(plan)
if __name__=='__main__':verify()
