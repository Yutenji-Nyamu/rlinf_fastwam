"""CPU-only Dojo camera transport, same two-hop AF_UNIX layout as native_shards.

The caller waits for the complete logical batch, then takes a private copy of
any shared data before issuing another step. No simulation or Kit process.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.connection import Listener, Client
import tempfile, os, sys, json, time, hashlib, importlib.util, statistics, subprocess, contextlib
import numpy as np


BASE=Path.home()/'deployment-20261204/bottle-terminal-fp32-56'
PLAN=json.loads((BASE/'plan.json').read_bytes())
sys.path.insert(0,str(Path(PLAN['training_source'])/'tools/dojo_grpo'))
import native_shards as ns
CAMS=('main_images','wrist_images')
CASES={'DG':(4,16),'DE':(2,8)}


def library():
    tools=Path(PLAN['python']).parent.parent/'lib/python3.11/site-packages/openpi_client/image_tools.py'
    sp=importlib.util.spec_from_file_location('raw_image_tools',tools)
    mod=importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod


RESIZE=library().resize_with_pad
def small(x):
    return RESIZE(x,224,224)


def shrink(obs):
    return {**obs,**{k:small(obs[k])for k in CAMS}}


def reply(root,mode,index,step):
    p=root/'accel67'/mode/str(index)/'case/worker'
    with np.load(p/'observations.npz')as f:
        obs={k:f[f'{step}_'+k]for k in CAMS+('states',)}
        obs.update(task_descriptions=json.loads((p/'measurement.json').read_bytes())['prompts'],extra_view_images=None)
        return dict(obs=obs,**{k:f['50_'+k]for k in ('rewards','terminations','truncations','counts','success')},
                    trial_profile={},trial_seconds=0.)


def digest(result):
    h=hashlib.sha256()
    def add(x):
        if isinstance(x,dict):
            for k in sorted(x):h.update(k.encode());add(x[k])
        elif isinstance(x,np.ndarray):
            h.update(str((x.shape,x.dtype)).encode());h.update(np.ascontiguousarray(x))
        else:h.update(json.dumps(x).encode())
    add(result)
    return h.hexdigest()


def shared(folder,n,mode):
    w,h=(224,224)if mode=='compact_shared' else (640,480)
    return {k:np.memmap(folder/(mode+k),dtype=np.uint8,mode='r+',shape=(n,*([]if i==0 else [2]),h,w,3))
            for i,k in enumerate(CAMS)}


def worker(root,folder,route,index,auth):
    workers,width=CASES[route]
    replies=[reply(root,route,index,t)for t in (0,50)]
    assert all(x['obs']['main_images'].shape==(width,480,640,3)for x in replies)
    slices=slice(index*width,(index+1)*width)
    buffers={m:shared(folder,width*workers,m)for m in ('raw_shared','compact_shared')}
    with Listener(str(folder/f'c{index}'),family='AF_UNIX',authkey=auth)as server:
        while True:
            with server.accept()as c:
                x=c.recv()
                if x is None:
                    c.send(None)
                    break
                mode=x['case']
                data=replies[x['index']%2]
                obs=data['obs']
                if mode.startswith('compact'):
                    obs=shrink(obs)
                if mode.endswith('shared'):
                    for k in CAMS: buffers[mode][k][slices]=obs[k]
                    obs={k:v for k,v in obs.items()if k not in CAMS}
                c.send(dict(ok=True,value=dict(data,obs=obs)))


def rpc(folder,auth,i,x):
    with Client(str(folder/f'c{i}'),family='AF_UNIX',authkey=auth)as c:
        c.send(x)
        if not c.poll(60):raise TimeoutError('timed out reading transport probe')
        return c.recv()


def broker(folder,route,auth):
    n,w=CASES[route]
    with Listener(str(folder/'cmain'),family='AF_UNIX',authkey=auth)as server, ThreadPoolExecutor(n)as pool:
        while True:
            with server.accept()as c:
                req=c.recv()
                if req is None:
                    list(pool.map(lambda i:rpc(folder,auth,i,None),range(n)))
                    c.send(None)
                    break
                batch=ns.parts(req,[w]*n)
                pieces=list(pool.map(lambda i:rpc(folder,auth,i,batch[i])['value'],range(n)))
                c.send(dict(ok=True,value=ns.merge_step(pieces)))


@contextlib.contextmanager
def service(root,folder,route):
    key=os.urandom(24)
    procs=[]
    try:
        for idx in range(CASES[route][0]+1):
            p=subprocess.Popen([PLAN['native_python'],'-Bu',__file__,'sub',root,folder,route,str(idx)],stdin=subprocess.PIPE)
            p.stdin.write(key)
            p.stdin.close()
            procs.append(p)
        deadline=time.monotonic()+60
        for k in ['main',*range(CASES[route][0])]:
            while not (folder/f'c{k}').is_socket():
                if any(p.poll()is not None for p in procs)or time.monotonic()>deadline:
                    raise RuntimeError('failed to start transport')
                time.sleep(.05)
        yield key
        rpc(folder,key,'main',None)
        for p in procs:assert p.wait(timeout=15)==0
    finally:
        for p in procs:
            if p.poll()is None:p.terminate()
        for p in procs:p.wait(timeout=20)


def run(root,route,nreps):
    n,w=CASES[route]
    total=n*w
    runs=[]
    with tempfile.TemporaryDirectory(prefix='cabinet80-',dir='/dev/shm')as tmp:
        folder=Path(tmp)
        buffers={}
        for name in ('raw_shared','compact_shared'):
            units=224*224*3 if name.startswith('compact')else 640*480*3
            for i,k in enumerate(CAMS):
                with (folder/(name+k)).open('xb')as stream:stream.truncate(total*(i+1)*units)
            buffers[name]=shared(folder,total,name)
        expected={}; source={}
        for tick in (0,1):
            z=ns.merge_step([reply(root,route,i,tick*50)for i in range(n)])
            source[tick]=digest(z)
            expected[tick]=digest(dict(z,obs=shrink(z['obs'])))
        with service(root,folder,route)as auth:
            cases=['reference','compact','raw_shared','compact_shared']
            for step in range(nreps+2):
                for name in (cases if step%2==0 else cases[::-1]):
                    tick=step%2
                    req=dict(op='step',mode='train'if route=='DG'else'eval',actions=np.zeros((total,50,14),np.float32),case=name,index=tick)
                    start=time.perf_counter()
                    ans=rpc(folder,auth,'main',req)['value']
                    if name in buffers:
                        ans['obs'].update({k:b.copy()for k,b in buffers[name].items()})
                    mid=time.perf_counter()
                    obs=ans['obs']
                    if not name.startswith('compact'):
                        with ThreadPoolExecutor(8)as pool:
                            obs={**obs,**{k:np.stack(list(pool.map(small,obs[k])))for k in CAMS}}
                    end=time.perf_counter()
                    runs.append(dict(name=name,i=step-2,s=mid-start,resize=end-mid,total=end-start,view=tick))
                    if not name.startswith('compact'):assert digest(ans)==source[tick]
                    assert digest(dict(ans,obs=obs))==expected[tick],(route,tick,name)
                    del ans,obs
        for name in cases:
            rows=[r['total']for r in runs if r['i']>=0 and r['name']==name]
            print(route,name,len(rows),statistics.median(rows),statistics.mean(rows),flush=True)
        return dict(route=route,producers=n,width=w,views=total,raw=source,tensor=expected,runs=runs)


if __name__=='__main__':
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    if sys.argv[1]=='sub':
        root,folder,route,i=sys.argv[2:]
        key=sys.stdin.buffer.read()
        assert len(key)==24
        if int(i)==CASES[route][0]:broker(Path(folder),route,key)
        else:worker(Path(root),Path(folder),route,int(i),key)
    else:
        d=Path(sys.argv[1])
        d.mkdir()
        for route in ('DE','DG'):
            report=run(d.parents[1],route,int(sys.argv[2]))
            (d/(route+'.json')).write_text(json.dumps(report))
