"""Send real archived commands to two resident CPU processes through the evaluation protocol."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys,json,tempfile,shutil,time,os,subprocess,hashlib
from switch155 import M,G,B,S,OPS,read,write
from profile156 import get,D
import fast156

def cases():
    for t in range(0,251,50):yield 44000,5,65,t,False
    for t in range(0,251,50):yield 44000,5,61,t,False
    yield 45000,5,924,0,False
    yield 45000,5,857,150,False
    yield 45000,5,857,150,True
    yield 45000,5,941,250,False
    yield 44000,7,8,600,False

def trial(where):
    from cabinet_collect113 import cpu_env,AP
    cfg=cpu_env()
    cfg['PYTHONPATH']=os.pathsep.join([str(where),str(B/'rlinf/docs/rpent_robotwin_pi05/visual_steering_20261202/gar'),cfg['PYTHONPATH']])
    assert not cfg['CUDA_VISIBLE_DEVICES']
    with subprocess.Popen([AP,'-Bu',where/'reactive142.py'],cwd=B/'rpent',env=cfg,
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)as p:
        rows=[]
        for step,k,seed,t,mode in cases():
            past,xyz,q,item=get(k,seed,t,step)
            msg=dict(inspect_only=mode,reset=(t==0 or seed not in (61,65)),seed=seed,
                     past=past.tolist(),xyz=xyz.tolist(),proposal=q.tolist())
            text=json.dumps(msg,allow_nan=False)+'\n'
            start=time.monotonic()
            p.stdin.write(text);p.stdin.flush()
            line=p.stdout.readline()
            if not line:raise RuntimeError(p.poll())
            r=json.loads(line);dt=time.monotonic()-start
            assert 'error'not in r,r
            rows.append(dict(seed=seed,cut=t,inspect=mode,elapsed=round(dt,3),
                label=r.get('decision',{}).get('route','metrics'),
                digest=hashlib.sha256(json.dumps(r,sort_keys=True).encode()).hexdigest()))
            print(where.name,seed,t,mode,round(dt,3),rows[-1]['label'],flush=True)
        p.stdin.close()
        assert p.wait(25)==0
    return rows

if __name__=='__main__':
    with tempfile.TemporaryDirectory(prefix='test156-',dir=G)as tmp,ThreadPoolExecutor(2)as pool:
        other=Path(tmp)
        for source in D.iterdir():
            if source.suffix in ('.py','.npz','.json'):shutil.copyfile(source,other/source.name)
        shutil.copyfile(M/'fast156.py',other/'fast156.py')
        script=other/'reactive142.py'
        write(script,fast156.patch(script.read_text()))
        a,b=pool.map(trial,[D,other])
        assert len(a)==len(b)==17
        for r,s in zip(a,b):
            assert r['digest']==s['digest'],(r,s)
            r['optimized']=s['elapsed']
        write(M/'wire156.json',dict(n=len(a),matched=len(a),rows=a,
            hash=hashlib.sha256(script.read_bytes()).hexdigest(),
            helper=hashlib.sha256((other/'fast156.py').read_bytes()).hexdigest()))
