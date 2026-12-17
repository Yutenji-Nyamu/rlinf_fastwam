"""NativeLoop.serve -> native_shards.serve -> RoboDojoEnv._rpc, CPU camera replays.

Only the simulated source behind reset/step is replaced with archived observations.
Use the installed handlers from the training deployment (no import of graphics).
The response digests include raw images, all state, text, rewards and masks.
"""
import ast, time, sys, os, json, subprocess, contextlib, traceback, tempfile, statistics
from types import SimpleNamespace
from multiprocessing.connection import Listener,Client
from pathlib import Path
import numpy as np
import sim_wire80 as wire
from sim_ipc80 import CASES,reply,digest,ns,PLAN

ROOT=Path(PLAN['training_source'])
TOOLS=ROOT/'tools/dojo_grpo'


def method(path,cls,name):
    cls_node=next(x for x in ast.parse(path.read_text()).body if isinstance(x,ast.ClassDef)and x.name==cls)
    fn=next(f for f in cls_node.body if isinstance(f,ast.FunctionDef)and f.name==name)
    tmp={}
    exec(compile(ast.Module([fn],type_ignores=[]),str(path),'exec'),dict(globals()),tmp)
    return tmp[name]


def tape(route,rank):
    path=Path(os.environ['WIRE_FRAMES'])/'accel67'/route/str(rank)/'tape.npz'
    with np.load(path)as f:return f['actions'].astype(np.float32)


def camera(folder,route,ref,rank,mode):
    n,w=CASES[route]
    frames=[reply(Path(os.environ['WIRE_FRAMES']),route,rank,t)for t in (0,50)]
    if wire.head_shape() != wire.SHAPE:
        # Replay from existing sources. Resize outside the measured transfers.
        from PIL import Image
        h,w_head,_=wire.head_shape()
        for frame in frames:
            obs=frame['obs']
            obs['main_images']=np.stack([np.asarray(Image.fromarray(x).resize(
                (w_head,h),Image.Resampling.BOX)) for x in obs['main_images']])
    expected=tape(route,rank)
    class Loop:
        env=SimpleNamespace(num_envs=w)
        cfg={'socket':str(folder/str(rank)),'authkey':str(folder/'authkey')}
        pools=dict(train=range(64),eval=range(32))
        progress=lambda *args,**kwargs:None
        serve=method(TOOLS/'native_entry.py','NativeLoop','serve')
        def reset(self,req):
            ids=req['layout_ids']
            return dict(obs=frames[0]['obs'],audit=dict(layout_ids=ids,layouts=ids,
                        registered_success_conditions=[1]*w,physical_reset_replacements=[0]*w))
        def step(self,req):
            assert np.array_equal(req['actions'],expected)
            return frames[req['tick']%2]
    if not ref:wire.worker(Loop)
    Loop().serve()


def relay(folder,route,ref,mode):
    n,w=CASES[route]
    def start(cfg,ignored,tmp,i,size,mode):
        assert size==w
        proc=subprocess.Popen([sys.executable,'-Bu',__file__,'source',folder,route,str(int(ref)),str(i),mode])
        return proc,folder/str(i),folder
    ns.spawn=start
    cfg=dict(output=str(folder),num_envs=w*n,eval_envs_per_card=w*n,train_sim_processes=n,
        eval_sim_processes=n,authkey=str(folder/'authkey'),gpu=5,socket=str(folder/'x'))
    if not ref:wire.broker(ns)
    ns.serve(cfg,None,mode)


@contextlib.contextmanager
def process(d,route,ref):
    n,w=CASES[route]
    mode='train'if route=='DG'else'eval'
    folder=d/('ref'if ref else'views')
    folder.mkdir()
    key=os.urandom(24)
    with (folder/'authkey').open('xb')as f:
        os.fchmod(f.fileno(),0o600)
        f.write(key)
    class Env:
        _rpc=method(ROOT/'rlinf/envs/robodojo/robodojo_env.py','RoboDojoEnv','_rpc')
        cfg=dict(reset_timeout=60,rpc_timeout=60)
        num_envs=n*w
        socket=str(folder/'x')
        _key=key
        gpu=5
    env=Env()
    env.mode=mode
    if not ref:wire.client(Env)
    p=subprocess.Popen([PLAN['native_python'],'-Bu',__file__,'relay',folder,route,str(int(ref)),mode])
    try:
        deadline=time.monotonic()+60
        while not (folder/'x').is_socket():
            if p.poll()is not None or time.monotonic()>deadline:raise RuntimeError('relay setup failed')
            time.sleep(.05)
        assert env._rpc('describe')['num_envs']==n*w
        yield env
        env._rpc('close')
        assert p.wait(timeout=30)==0
    finally:
        if p.poll()is None:
            p.terminate()
            p.wait(30)
        (folder/'authkey').unlink(missing_ok=True)


def run(d,route,reps):
    d.mkdir(mode=0o700)
    assert len(str(d.absolute()))<95
    import torch
    group=8 if route=='DG'else 1
    n,w=CASES[route]
    jobs=n*w
    common={}
    values=[]
    with process(d,route,True)as a,process(d,route,False)as b:
        states=[]
        def check_sizes(obs):
            assert obs['main_images'].shape==(jobs,*wire.head_shape())
            assert obs['wrist_images'].shape==(jobs,2,*wire.SHAPE)
        for client in [a,b]:
            obs=client._rpc('reset',layout_ids=[i//group for i in range(jobs)],group_size=group,request_id=1)
            check_sizes(obs['obs'])
            states.append(digest(obs))
        assert len(set(states))==1
        keep=None
        actions=np.concatenate([tape(route,rank)for rank in range(n)])
        for k in range(reps+2):
            for env in ([a,b]if k%2==1 else[b,a]):
                start=time.monotonic()
                ans=env._rpc('step',actions=actions,tick=k)
                end=time.monotonic()
                check_sizes(ans['obs'])
                h=digest(ans)
                assert common.setdefault(k%2,h)==h
                if k==0 and env is b:
                    keep=torch.from_numpy(ans['obs']['wrist_images'])
                    saved=digest(keep.numpy())
                values.append(dict(name='socket'if env is a else'shared',i=k-2,s=end-start))
                del ans
        assert saved==digest(keep.numpy())
    for key in ('socket','shared'):
        nums=[r['s']for r in values if r['name']==key and r['i']>=0]
        print(route,key,len(nums),statistics.median(nums),statistics.mean(nums),flush=True)
    (Path(os.environ['WIRE_OUT'])/(route+'.json')).write_text(json.dumps(dict(route=route,lanes=jobs,reset=states[0],
        frames=common,calls=values,head=list(wire.head_shape()),old_tensor_retained=True)))


if __name__=='__main__':
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    if sys.argv[1]=='source':
        camera(Path(sys.argv[2]),sys.argv[3],bool(int(sys.argv[4])),int(sys.argv[5]),sys.argv[6])
    elif sys.argv[1]=='relay':
        relay(Path(sys.argv[2]),sys.argv[3],bool(int(sys.argv[4])),sys.argv[5])
    else:
        root=Path(sys.argv[1]);root.mkdir(mode=0o700)
        os.environ['WIRE_OUT']=str(root)
        os.environ['WIRE_FRAMES']=str(root.parents[1])
        with tempfile.TemporaryDirectory(prefix='bottle-wire80-')as folder:
            for route in reversed(CASES):run(Path(folder)/route,route,int(sys.argv[2]))
