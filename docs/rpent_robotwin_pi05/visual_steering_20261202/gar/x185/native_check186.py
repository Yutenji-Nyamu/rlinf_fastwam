"""Run as a standalone CPU-only fixture, from the checked-out GAR sources."""
import ast, contextlib, hashlib, io, json, os, sys, tempfile, time
from pathlib import Path
from types import SimpleNamespace as S
from unittest.mock import patch

import numpy as np
import evalprep
import native_run186 as n


def check():
    # Keep the fixture isolated from the GPU runtime and do not import server modules.
    root=n.HERE.parent
    sys.path.insert(0,str(root/'baselines183'))
    import xrun
    # Apply only the existing rollout182 -> evalworker transformation; the other
    # stages depend on private simulator assets. Import just its pure functions.
    text=(n.HERE/'evalprep.py').read_text()
    start=text.index("    src=A/'rollout182.py'")
    code="def worker_source():\n"+text[start:text.index("    emit('evalworker.py'")]+"    return s"
    ns=dict(A=root,edit=evalprep.edit)
    exec(code,ns)
    nodes=ast.parse(ns['worker_source']()).body

    class Task:
        def __init__(self,at):
            self.at=at; self.take_action_cnt=0; self.actor_pose=True;self.eval_success=False;self.scene=S(step=lambda:None)
        def _update_render(self):pass
        def check_success(self):return self.eval_success
        def take_action(self,action,action_type):
            assert action.shape==(16,) and action_type=='ee'
            self.take_action_cnt+=1;self.eval_success=self.take_action_cnt==self.at

    def make(t,seed,*_):
        return S(task=Task(31 if t==0 else 301 if t==1 and seed==152 else -1),t=t,step=0,limit=303 if t==1 and seed==152 else 35,seed=seed)
    def ee(task):return (np.arange(16,dtype='f8').reshape(2,8)+task.take_action_cnt,None)
    def img(task):return np.full((3,2,2,3),task.take_action_cnt%255,dtype=np.uint8)

    class Policy:
        def __init__(self):self.records=[]
        def predict(self,obs,out,text,seed):
            with np.load(obs) as z:self.records.append((text,seed,z['ee'].tobytes(),z['rgb'].tobytes()))
            u=np.random.default_rng(seed).standard_normal((30,16))
            np.savez(out,raw=np.zeros((30,20)),action=u)
            return u,0.001

    panel=n.read(n.PANEL)
    names=[t['task'] for t in panel['tasks']]
    def frame(task,*_):return ({k:dict(intrinsic_cv=np.eye(3),extrinsic_cv=np.eye(4)) for k in range(3)},img(task))
    def write(p,data):p.write_text(json.dumps(data))
    sys.modules['verify148']=S(Controller=None)
    os.environ['CUDA_VISIBLE_DEVICES']=''
    context=dict(Path=Path,read_ee=ee,np=np,json=json,os=os,time=time,hashlib=hashlib,tasks=names,trace=lambda ep:(np.zeros(2),np.zeros(3)),patch=patch,now=time.monotonic,camera_frame=frame,CAM=list(range(3)),plan_of=lambda _:dict(),write=write)
    exec(compile(ast.Module(body=[f for f in nodes if isinstance(f,ast.FunctionDef) and f.name in ('pack','execute','clean','encode')],type_ignores=[]),'evalworker.py','exec'),context)
    worker=S(tasks=names,scene=make,execute=context['execute'],close=lambda ep:None)
    p=Policy()

    with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
        output=Path(tmp)
        client=n.Native(p,output)
        for t,entry in enumerate(panel['tasks']):
            b=dict(task=names[t],sha256=entry['bank_sha256'],by_seed={str(s):dict(text=f"bank {s}") for s,*_ in entry['cases']},training_scene_overlap=[])
            values=list(n.run(worker,client,entry,t,b,output,'mock'))
            assert len(values)==48 and [x['seed'] for x in values]==[case[0] for case in entry['cases']]
            count=len(p.records)
            assert values==list(n.run(worker,client,entry,t,b,output,'mock')) and len(p.records)==count
            if t==1:assert values[0]['steps']==301 and values[0]['success'] and not values[0]['by300']
            if t>1:assert all(r['steps']==35 and not r['success'] for r in values)
            if t==0:
                assert all(r['steps']==31 and r['success'] for r in values)
                ref=Policy();arg=S(instruction='bank',root=output/'old')
                with patch.multiple(xrun,reset=lambda b,s:make(0,s),released=lambda e:None,view=img,report=lambda t,e:np.zeros(8),state=ee):
                    for seed,*_ in entry['cases']:assert xrun.episode(b,seed,arg,ref)
                assert p.records==ref.records and len(ref.records)==96
    print('PASS 240 seeds, resumable; 48 drawer x 2 calls same input as 183; 301+ and limit checked;',len(p.records),'calls')


if __name__ == "__main__":
    check()
