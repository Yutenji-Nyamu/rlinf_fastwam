"""Export earlier autonomous runs and the controls for the GAR follow study.
Run in the existing review directory. No weight, log, local paths or account metadata.
"""
from pathlib import Path
import os,zipfile,json,re,io,hashlib,time
import numpy as np
P=Path(__file__).resolve().parent
G=P.parent
dst=G/'archive170'
def read(p):return json.loads(p.read_bytes())
def sha(f):
    h=hashlib.sha256()
    with f.open('rb')as i:
        for b in iter(lambda:i.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def clean(row):
    data=json.dumps(row,ensure_ascii=False,allow_nan=False).encode()
    assert not re.search(rb'(?i)(/home/|/data[0-9]?/|password|passwd|token=|https?://|api.key|ssh-|github_pat_|bearer )',data)
    return data+b'\n'
def numeric(f):
    assert f.resolve()==f and f.is_file()
    raw=f.read_bytes()
    if f.suffix=='.npz':
        with np.load(io.BytesIO(raw),allow_pickle=False)as z:
            shapes={k:z[k].shape for k in z.files if re.fullmatch(r'[.a-zA-Z0-9_-]+',k) and z[k].dtype.kind in 'ifub'}
            assert shapes and len(shapes)==len(z.files)
    else:
        a=np.load(io.BytesIO(raw),allow_pickle=False)
        assert a.dtype.kind in 'ifub' and a.ndim==2
        shapes={'q':a.shape}
    return raw,shapes
def put(z,name,data):
    h=zipfile.ZipInfo(name,(2026,12,24,0,0,0))
    h.compress_type=zipfile.ZIP_DEFLATED if name.endswith(('.json','.jsonl','.npy'))else zipfile.ZIP_STORED
    z.writestr(h,data)
def pack(folder,step,n,success):
    name=f'expert-{step}-n{n}.zip'
    row=dict(steps=0,proposals=0,model_step=step,denoising_steps=n,episodes=192,success=success,results=[])
    ss=sorted(folder.glob('seed-*'),key=lambda x:int(x.name.split('-')[1]))
    assert len(ss)==192 and folder.resolve()==folder
    with zipfile.ZipFile(dst/(name+'.part'),'w')as z:
        for d in ss:
            a=read(d/'initial.json')
            r=read(d/'result.json')
            seed=a['seed'];assert d.name==f'seed-{seed}' and seed==r['seed'] and d.resolve()==d
            cp=Path(a.pop('checkpoint'))
            assert cp.name==f'global_step_{step}' and cp.parents[1].name=='gar117-raw'
            a['model']='gar117-raw';a['checkpoint_step']=step
            assert a['denoising_steps']==n and a['horizon']==50
            seq=[json.loads(x)for x in (d/'chunks.jsonl').read_bytes().splitlines()]
            assert len(seq)==len(list(d.glob('input-*.npz')))==r['calls']
            assert seq[0]['start']==0 and all(x['end']==y['start'] for x,y in zip(seq,seq[1:]))
            assert seq[-1]['start']<r['steps']<=seq[-1]['end']
            rel=d.name+'/'
            put(z,rel+'initial.json',clean(a))
            put(z,rel+'result.json',clean(r))
            put(z,rel+'chunks.jsonl',b''.join(clean(c)for c in seq))
            for what in ('initial','final'):
                b=(d/(what+'.png')).read_bytes()
                assert b.startswith(b'\x89PNG')
                put(z,rel+what+'.png',b)
            b,shapes=numeric(d/'scorer.npz')
            assert shapes['step_xyz_tcp_grip_qpos'][0]==r['steps']
            put(z,rel+'scorer.npz',b)
            for c in seq:
                f=d/('input-%04d.npz'%c['start'])
                b,shapes=numeric(f)
                assert shapes['actions']==(50,14) and shapes['state']==(14,) and shapes['head']==(240,320,3) and shapes['wrists']==(2,240,320,3)
                put(z,rel+f.name,b)
            row['steps']+=r['steps'];row['proposals']+=len(seq)
            row['results'].append(dict(seed=seed,success=r['native_success'],steps=r['steps']))
        assert sum(e['success']for e in row['results'])==success
        put(z,'results.json',clean(row))
    return name,row
def follow():
    name='follow-44k.zip'
    f=G/'handoff159/gar152-one-global_step_44000-follow.npz'
    metrics=read(f.with_suffix('.json'))
    b,sh=numeric(f)
    assert len(sh)==440 and len(metrics['rows'])==93
    assert all(shape==(50,14)for shape in sh.values())
    assert set(sh)=={row['name']+'-'+i for row in metrics['rows']for i in row['response']}
    with zipfile.ZipFile(dst/(name+'.part'),'w')as z:
        put(z,'model44k.npz',b)
        put(z,'model44k.json',clean(metrics))
        attempts=passed=0
        for path in sorted((P/'interval157').glob('*.json')):
            assert re.fullmatch(r'\d+-[a-z_]+-0[.](25|5|75)[.]json',path.name),path.name
            a=read(path);attempts+=1
            put(z,'interval/'+path.name,clean(a))
            f=path.with_suffix('.npy')
            if f.exists():
                assert a['success'] and a['settled'] and a['same_state']
                b,shape=numeric(f)
                assert shape['q'][1]==14
                put(z,'interval/'+f.name,b);passed+=1
        assert attempts==279 and passed==259
    return name,dict(groups=93,probes=440,held_out=172,interval_trials=attempts,interval_success=passed)
def save(record,entry):
    name,meta=entry;f=dst/name;tmp=dst/(name+'.part')
    with zipfile.ZipFile(tmp)as z:assert z.testzip()is None
    if f.exists():assert sha(f)==sha(tmp)
    tmp.replace(f)
    record[name]={**{k:v for k,v in meta.items()if k!='results'},'sha256':sha(f),'bytes':f.stat().st_size}
    print(name,record[name],flush=True)
def main():
    dst.mkdir(exist_ok=True,mode=0o700)
    assert dst.resolve()==dst and dst.stat().st_uid==os.getuid()
    record={}
    save(record,follow())
    for step,n,success in [(50000,1,182),(50000,10,184),(46000,10,182),(30000,10,180)]:
        root=G/('raw-selection' if n==10 else 'trial140/before/selection')
        folder,=(root/'rollouts').glob(f'*-{step}-*/formal/A')
        save(record,pack(folder,step,n,success))
    guide="""# Single-task baselines and GAR follow controls

The four expert ZIPs contain 192 fixed put_object_cabinet scenes each, with 50 actions per prediction and a 700-step limit. N1 and N10 refer to inference iterations. The initial 50k weights are shared. The first three digits in a scene name are not a scene index, use its complete numeric seed.

Each seed has initial and final PNGs, the initial calibration and state, task outcome, chunk boundaries, noise seeds, decision-time head and wrist images, state and proposed joint actions in input-*.npz, and per-step scoring states in scorer.npz. The terminal action chunk can end early. There are no continuous videos in these four files.

follow-44k.zip contains gar152-one 44k baseline outputs in model44k.npz, 93 groups and 440 conditional predictions. Each 50 by 14 array is named for the group and target coefficient in model44k.json. The interval folder contains 279 physical tests of intermediate routes, including the 259 stable state sequences. These are distinct from task success evaluations. The 172 extra quarter probes are checks on numerical response. To reproduce the inputs, use gar/154 and the gar/166 full training pool. The existing training data are unchanged.
"""
    (dst/'README.md').write_text(guide)
    (dst/'manifest.json').write_bytes(clean(record))
if __name__=='__main__':main()
