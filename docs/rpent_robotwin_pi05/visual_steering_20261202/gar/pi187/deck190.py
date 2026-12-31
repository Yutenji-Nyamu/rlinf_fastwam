"""Build an isolated continuation deck. First 8M windows and step-125000 cosine schedule are immutable."""
from draw190 import E,U,read,write,D,T,R,J,sha,np,shutil,Path,os,sys,json,hashlib
import runner187 as tr
from production185 import env as envbase
X=D.with_name('main187-cont200-64-12')
CAP=200000
ANCHOR=180000
def environment(gpus):
    env=tr.env(gpus)
    env['PYTHONPATH']=envbase(X)['PYTHONPATH']
    return env
def recipe():
    cfg=read(tr.job/'recipe.json')
    assert cfg['batch']==64 and cfg['policy']=='pi187_sem50_h160_k20_d74_cos2'
    o=cfg['optimizer']
    assert o['total_training_steps']==125000 and o['min_lr']==2.5e-6 and o['lr_scheduler']=='lerobot_cosine_decay_with_warmup'
    return dict(cfg,steps=CAP,candidates=[CAP,'lowest_distinct_500',ANCHOR],retained=[CAP,ANCHOR])
def replace(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
def active(part):
    write(X/'active159.json',dict(part=part,map=str(U/'active'/f'64-{part}'/'slots.npy')))
def verify():
    r=read(E/'draw-check.json')
    assert r['prefix_unchanged'] and r['steps']==CAP and r['prefix_sha']==read(T/'draw-check.json')['draw_sha']
    assert r['manifest']==sha(U/'dense158/manifest159.json') and r['max_gib']<1100
    draws=np.load(U/'draws64.npy',mmap_mode='r')
    assert hashlib.sha256(draws.tobytes()).hexdigest()==r['draw_sha']
    assert np.array_equal(draws[:8000000],np.load(J/'draws64.npy',mmap_mode='r'))
    edges=read(U/'draws64.json')['edges']
    assert edges[:31]==tr.plan() and edges[36]==150000 and edges[-1]==CAP and len(edges)==49
    spec=read(X/'production.json')
    assert spec['updates']==CAP and spec['data']==r and spec['anchors']==[ANCHOR,CAP]
    assert all(sha(X/k)==val for k,val in spec['code'].items())
    assert read(E/'continue-recipe.json')==recipe()
    return edges
def build():
    assert read(tr.job/'retention118.json')['latest']<125000
    tr.plan()
    X.mkdir(exist_ok=True)
    src=read(D/'production.json')
    for f in D.iterdir():
        if f.suffix not in ('.py','.json','.npy') or f.name in ('production.json','active159.json'):continue
        b=f.read_bytes()
        if f.name=='train142.py':
            t=replace(b.decode(),'a.gar_keep=[125000,112500]','a.gar_keep=[200000,180000]')
            t=replace(t,'if mode!="run" else 125000','if mode!="run" else 200000')
            t=replace(t,"[125000,'lowest_distinct_500',112500]","[200000,'lowest_distinct_500',180000]")
            assert 'total_training_steps==125000' in t
            b=t.encode()
        if f.name=='storage159.py':
            b=b.replace(b'125000',b'200000').replace(b'112500',b'180000')
            assert b'selected = [200000, other, 180000]' in b
        if f.suffix=='.py':compile(b,f.name,'exec')
        (X/f.name).write_bytes(b)
    active(30)
    code={f.name:sha(f)for f in X.iterdir() if f.suffix in ('.py','.npy','.json') and f.name not in ('active159.json','production.json')}
    write(X/'production.json',dict(src,code=code,updates=CAP,anchors=[ANCHOR,CAP],data=read(E/'draw-check.json')))
    write(E/'continue-recipe.json',recipe())
    assert verify()[-1]==CAP
def dry():
    # Use the actual parser for a real fill and seven resume boundaries without writing a checkpoint.
    import subprocess
    code=r"""
import train142 as d
import inspect,json
from pathlib import Path
from unittest.mock import patch
from omegaconf import OmegaConf
u=Path(d.READ(d.HERE/'active159.json')['map']).parents[2]
want=d.READ(u.parent/'continue-recipe.json')
orig=d.READ
def simulate(f):
    if f.name=='retention118.json':return dict(latest=start)
    if f.name=='size_complete.json':return dict(step=start)
    if f.name=='active159.json':return dict(part=part,map=str(u/'active'/f'64-{part}'/'slots.npy'))
    return orig(f)
import style_data152 as data
edges=data.edges(64)
x=inspect.getsource(d.main).split('    recipe=',1)[1].split('    job.mkdir',1)[0]
job,cfg=d.prepare('fill')
assert cfg.actor.fill159 and not cfg.runner.resume_dir
for part in [30,31,35,36,42,43,47]:
    start=edges[part]
    with patch.object(d,'READ',simulate):
        job,cfg=d.prepare('run')
    assert cfg.runner.max_steps==edges[part+1] and cfg.runner.resume_dir.endswith('_'+str(start))
    assert cfg.actor.optim.total_training_steps==125000
    assert cfg.actor.map159==str(u/'active'/f'64-{part}'/'slots.npy')
    mode='run'
    assert json.dumps(eval(x.strip()),indent=2)==json.dumps(want,indent=2)
print('real config prefill + seven restarts, optimizer and retention OK',flush=True)
"""
    subprocess.run([tr.PY,'-Bu','-c',code],cwd=tr.B,env=environment(''),check=True)
if __name__=='__main__':
    if sys.argv[1:]==['prepare']:build();dry()
    else:print(verify())
