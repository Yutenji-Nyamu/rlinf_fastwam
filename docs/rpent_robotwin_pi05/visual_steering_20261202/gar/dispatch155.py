"""Assign whole scenes within a single card. A scene is claimed once, before its first condition."""
from pathlib import Path
import os,sys,json,fcntl,time,tempfile,hashlib,subprocess,shutil
from switch155 import G,W,M,S,OPS,B,read,write
from concurrent.futures import ProcessPoolExecutor
D=M/'transfer-worker155'
DIRS=('eval155ext','eval155','eval149')
def setup(root,plan):
    if len(plan['lanes'])!=24:return
    lanes=plan['lanes']
    assert all(len(l)==8 for l in lanes)and len({s for l in lanes for s, in l})==192
    for parity in (0,1):
        write(root/f'pending155-{parity}.json',dict(todo=lanes[parity::2],taken=[]))
def assign(root,card,idx,plan):
    if len(plan['lanes'])!=24:
        yield from plan['lanes'][idx]
        return
    p=idx%2
    assert card==5+p
    state=root/f'pending155-{p}.json'
    while True:
        with (root/f'take155-{p}.lock').open('ab')as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            data=read(state);todo=data['todo']
            home=idx//2
            src=home if todo[home]else max(range(12),key=lambda j:len(todo[j]))
            if not todo[src]:return
            work=todo[src].pop(0)
            data['taken'].append([idx,2*src+p,*work])
            write(state,data)
        yield work

def header():
    return """HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'native141'))
sys.path.insert(1,str(HERE.parent))
from dispatch155 import assign"""
def build():
    D.mkdir(exist_ok=True)
    code=(G/'native141/group141.py').read_text()
    old="for index,seeds in enumerate(manifest['lanes'][lane]):"
    assert code.count(old)==1
    code=code.replace('HERE=Path(__file__).resolve().parent',header()).replace(old,
        'for index,seeds in enumerate(assign(root,card,lane,manifest)):')
    compile(code,'group141.py','exec')
    write(D/'group141.py',code)
def adapt(code):
    if 'dispatch155 import setup' in code:return code
    head="    def execute(root,cfg,ops):"
    old="            return launch(root,cfg,ops)"
    assert code.count(head)==code.count(old)==1
    return code.replace(head,head+"""
        import sys
        sys.path.insert(0,str(HERE.parent/'review146'))
        from dispatch155 import setup,D as worker_dir,verify as verify_transfer
        sys.path.pop(0)
        # The model server uses its existing absolute path. Only the worker loop is adapted.
""").replace(old,"""            if len(cfg['lanes'])==24:
                setup(root,cfg)
                launch.__globals__['HERE']=worker_dir
            rv=launch(root,cfg,ops)
            if len(cfg['lanes'])==24:print('same-card transfers',verify_transfer(root,cfg),flush=True)
            return rv""")
def verify(root,plan):
    claims=[];shift=0
    for parity in (0,1):
        data=read(root/f'pending155-{parity}.json')
        assert not any(data['todo'])and len(data['taken'])==96
        for actual,orig,k in data['taken']:
            assert actual%2==orig%2==parity and [k]in plan['lanes'][orig]
            claims.append(k);shift+=int(actual!=orig)
    assert len(set(claims))==192
    return shift
def task(args):
    root,plan,lane,scale=args
    import random
    rng=random.Random(155+lane+scale)
    n=0
    for work in assign(root,5+lane%2,lane,plan):
        n+=1
        time.sleep(rng.uniform(.0002,.002)*(10 if lane==scale else 1))
    return n

def dry():
    from run152 import env,PY
    plan=read(S/'runtime-global_step_45000/plan.json')
    build()
    moved=[]
    with tempfile.TemporaryDirectory()as tmp, ProcessPoolExecutor(24) as pool:
        root=Path(tmp)
        for exp in range(8):
            setup(root,plan)
            counts=list(pool.map(task,[(root,plan,i,exp)for i in range(24)]))
            assert sum(counts)==192
            moved.append(verify(root,plan))
        for name in DIRS:
            src=G/name/'eval142.py'
            patched=adapt(src.read_text())
            compile(patched,str(src),'exec')
            fake=G/('test-'+name+'-155')
            fake.mkdir(exist_ok=True)
            write(fake/'eval142.py',patched)
            smoke="""from pathlib import Path
import sys,tempfile
from eval142 import bind
from dispatch155 import D,read,verify,assign
a,g=bind(Path(sys.argv[1]))
fn,=[c.cell_contents for c in g.execute.__closure__ if callable(c.cell_contents) and c.cell_contents.__name__=='execute']
assert fn.__code__.co_consts and 'eval142_policy.py' in str(fn.__code__.co_consts)
def check(root,cfg,ops):
    assert HERE==D
    for lane in range(24):
        list(assign(root,5+lane%2,lane,cfg))
    verify(root,cfg)
fn.__globals__.update(D=D,assign=assign,verify=verify)
fn.__code__=check.__code__
with tempfile.TemporaryDirectory()as tmp:
    g.execute(Path(tmp),read(Path(sys.argv[2])),sys.argv[1])"""
            e=env(fake);e['PYTHONPATH']=str(M)+':'+str(G/name)+':'+e['PYTHONPATH']
            subprocess.run([PY,'-Bu','-c',smoke,OPS,S/'runtime-global_step_45000/plan.json'],
                    cwd=fake,env=dict(e,CUDA_VISIBLE_DEVICES=''),check=True)
    print('dispatch passed',moved,flush=True)
    return moved

def main():
    moved=dry()
    if sys.argv[1]=='check':return
    assert sys.argv[1]=='start' and not (G/'handoff154/started.json').exists()
    base=W/'dispatch-originals'
    base.mkdir(exist_ok=True)
    from run152 import env,PY
    saved={};sources={}
    try:
        for name in DIRS:
            f=G/name/'eval142.py'
            old=base/f'{name}.py'
            if not old.exists():shutil.copy2(f,old)
            s=adapt(old.read_text())
            assert f.read_text() in (old.read_text(),s)
            saved[f]=old
            write(f,s)
            sources[name]=hashlib.sha256(f.read_bytes()).hexdigest()
        with tempfile.TemporaryDirectory()as tmp:
            for command in [[M/'evaluate154.py','plan'],[M/'careful155.py','plan'],
                    [G/'eval149/eval142.py','plan','--ops',OPS,'--output',Path(tmp)/'ab',
                     *[Path(read(G/'finished.json')['raw']).parents[2]/'gar143-one/checkpoints'/f'global_step_{s}' for s in (50000,48000,45000)]]]:
                subprocess.run([PY,'-Bu',*command],cwd=B,env=dict(env(Path(command[0]).parent),CUDA_VISIBLE_DEVICES=''),check=True)
    except BaseException:
        for f,p in saved.items():shutil.copy2(p,f)
        raise
    rec=dict(workers=24,card=12,seeds=192,tested=len(moved)*192,transfers=moved,source=sources)
    write(W/'dispatch.json',rec)
    write(M/'passed-dispatch155.json',rec)
    print('installed',rec)
if __name__=='__main__':main()
