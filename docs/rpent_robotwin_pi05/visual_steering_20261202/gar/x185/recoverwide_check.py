"""Verify all training starts with the deployed X image reader and 160-step labels, CPU only."""
import os,sys,time,ast,json,hashlib,traceback,subprocess
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from recoverwide import X,D,H,read,save,load,digest
import xdata as xd
from select182 import events
from frames182 import Pixels
from recoverwide_action import aligned
TARGET='issued'
JOBS=D/'checks_issued'
def encoder():
    source=X/'xmodel.py'
    fn=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef)and n.name=='encode')
    scope=dict(np=np,Rotation=Rotation)
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(source),'exec'),scope)
    return scope['encode']
def one(r,encode,fk):
    f=D/'frames'/r['key'];job=JOBS/r['key']
    if (job/'pass.json').is_file():
        item=read(job/'pass.json')
        assert item['target']==TARGET and item['control']==r['control'] and item['sha256']==r['sha256']
        return item
    job.mkdir(parents=True,exist_ok=True)
    n=r['n'];cut=r['cut'];steps=np.arange(cut,n)
    assert f==Path(r['folder']) and r['source']=='replayed' and r['stable'] and r['success'] and r['valid']
    assert r['spp']==32 and r['drift']<1e-5 and n==r['stop']==r['frames'] and list(steps)==r['starts']
    assert xd.digest(f/'rgb.zst')==r['sha256'] and (f/'rgb.zst').stat().st_size==r['bytes']
    raw=load(f/'execution.npz')
    assert raw['act'].shape==(n,14) and digest(raw['act'])==r['control']
    assert np.isfinite(raw['intrinsic']).all() and np.isfinite(raw['extrinsic']).all()
    assert raw['extrinsic'].shape==(n,3,3,4)and raw['intrinsic'].shape==(3,3,3)
    assert len(raw['robot'])==n+1 and len(raw['w'])==n+1
    src=D/'candidate'/(r['key']+'.npz')
    if not src.is_file():src=H/'xremedy186_pack/control'/r['key']/'execution.npz'
    check=load(src)
    for name in ('q','robot','after','w'):
        assert np.max(np.abs(raw[name]-check[name]))<1e-5
    q=np.load(f/'q.npy')
    assert np.array_equal(q,raw['q']) and json.loads(json.dumps(events(q,r['t'])))==r['events']
    ee=encode(fk.ee(q))
    state,action=aligned(r,raw,fk,encode,TARGET)
    assert np.array_equal(state,ee[cut:-1])
    issued=read(D/'issued'/(r['key']+'.json'))
    assert issued['control']==r['control'] and digest(state)==issued['observed']
    assert digest(ee[cut+1:])==issued['plain'] and digest(action)==issued['encoded']
    # Recreate the label sequence independently from the command table, with no temporal shift.
    commands=encode(fk.ee(raw['act']))
    assert np.array_equal(commands[cut:n],action)
    assert state.shape==action.shape==(n-cut,20)
    valid=np.minimum(160,n-steps)
    zeros=np.zeros(len(steps),int)
    table=np.stack([zeros,steps,zeros,np.arange(n-cut)],axis=1)
    np.save(job/'lookup.npy',table)
    save(job/'sources.json',[['replayed',str(f)]]);save(job/'prompts.json',[r['text']])
    old=xd.old.D;xd.old.D=job
    try:reader=xd.Frames()
    finally:xd.old.D=old
    hashes=np.load(f/'views.npy');images=Pixels(f)
    try:
        for j,i in enumerate(steps):
            views=images[i]
            assert hashlib.blake2b(views,digest_size=16).digest()==hashes[i].tobytes()
            inp,index=reader[j]
            assert index==0 and reader.prompts[index]==r['text']
            assert np.array_equal(inp,np.stack([xd.resize(Image.fromarray(v))for v in views]))
            target=action[table[j,3]+np.minimum(np.arange(160),valid[j]-1)]
            assert np.array_equal(target,commands[np.minimum(i+np.arange(160),n-1)])
    finally:
        images.close()
        if reader.photos:reader.photos.close()
    rec={k:r[k]for k in ('key','n','t','seed','branch','prefix_type','failure','mode','cut','control','original_error','drift','bytes','sha256')}
    rec.update(checked_windows=len(steps),checked_rgb=len(steps),teacher=r.get('teacher_used',True),
        peak0_mm=round(float(1000*(raw['w'][:,0,2]-raw['w'][0,0,2]).max()),2),
        dq_max=float(np.abs(np.diff(q[cut:,[0,1,2,3,4,5,7,8,9,10,11,12]],axis=0)).max()),
        target=TARGET,registered_hash=digest(ee[cut+1:]),action_hash=digest(action),state_hash=digest(state))
    save(job/'pass.json',rec)
    return rec
def worker(ix,n):
    os.nice(11);fk=xd.FK();encode=encoder()
    while not (D/'hold').exists():
        ready=(D/'pool.json').exists()
        source=D/('pool.json'if ready else 'partial.json')
        if not source.is_file():time.sleep(3);continue
        jobs=read(source)['items']
        for r in jobs:
            if (r['seed']+r['t'])%n==ix:one(r,encode,fk)
        if ready or (D/'hold').exists():return
        time.sleep(6)
def final():
    rows=read(D/'pool.json')['items'];table=[read(JOBS/r['key']/'pass.json')for r in rows]
    assert len(set(r['key'] for r in table))==len(table)
    for v,r in zip(table,rows):
        assert v['control']==r['control']and v['sha256']==r['sha256']and v['checked_windows']==len(r['starts'])==v['checked_rgb']
    report=dict(episodes=len(table),frames=sum(r['n']for r in table),starts=sum(r['checked_windows']for r in table),
                size=sum(r['bytes']for r in table),items=table)
    report['target']=TARGET
    save(D/'verified_issued.json',report);print('verified',report['episodes'],report['frames'],report['starts'])
def run(n):
    ps=[subprocess.Popen([sys.executable,'-Bu',Path(__file__).resolve(),str(i),str(n)])for i in range(n)]
    result=[p.wait()for p in ps]
    print('exit',result,flush=True)
    assert not any(result)
    if (D/'pool.json').is_file():final()
if __name__=='__main__':
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    if len(sys.argv)==3:worker(*map(int,sys.argv[1:]))
    else:run(5)
