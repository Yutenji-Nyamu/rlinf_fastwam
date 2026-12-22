"""Turn a verified takeover tape into one new, real three-camera recovery start."""
from pathlib import Path
import json,numpy as np,hashlib,sys
here=Path(__file__).resolve().parent
g=here.parent
read=lambda f:json.loads(f.read_bytes())
def build():
    out=here/'bank148'
    out.mkdir(exist_ok=True)
    rows=[]
    hold={int(k.split('-')[1]) for k in read(here/'films148.json')[:10]}
    for path in sorted((here/'tapes').glob('*.npz')):
        key=path.stem
        old=key.startswith('prev_')
        src=g/('guided-selection'if old else 'one-selection143')
        step,budget,seed=map(int,key.split('_')[-3:])
        with np.load(path,allow_pickle=False)as a:
            r=json.loads(str(a['meta']))
            s=a['sensors'];act=a['commands']
        bits=r['bits'] if old else int(np.load(here/'contacts148'/(key+'.npy'))[-1,14])
        if bits==3:continue
        assert r['seed']==seed and seed not in hold
        assert r['job']['cut']==100 and r['job']['keep'] and r['rise']>=80
        assert len(act)+1==len(s)==r['job']['end']+1 and s.shape[1]==28
        assert s[124,8]-s[100,8]>.05 and s[192,2]-s[0,2]>.079
        jobs=read(src/('candidates.json' if old else 'candidates-all.json'))
        job,=[j for j in jobs if j['step']==step and j['mode']=='guided-k'+str(budget)]
        folder=src/'rollouts'/job['label']/'formal/A'/('seed-'+str(seed))
        with np.load(folder/'scorer.npz')as f:
            dif=float(abs(f['step_xyz_tcp_grip_qpos'][:100,1:]-s[1:101]).max())
            assert dif<1e-5,(key,dif)
        with np.load(folder/'input-0100.npz')as f:
            state=f['state']
            rgb=np.concatenate((f['model_head'][None],f['wrists']))
        assert rgb.shape==(3,240,320,3) and rgb.dtype==np.uint8 and all(np.ptp(x)>0 for x in rgb)
        assert abs(state-s[100,-14:]).max()<1e-5
        action=s[101:151,-14:].astype('f')
        assert np.isfinite(action).all() and action[11,6]>.999
        text=read(folder/'initial.json')['goal']
        cam=here/'cameras'/path.name
        extra={}
        if cam.exists():
            with np.load(cam)as z:
                assert np.allclose(z['state'][0],state,atol=1e-5)
                assert np.allclose(z['action'][:50],action,atol=1e-5)
                assert str(json.loads(str(z['meta']))['text'])==text
                extra['max_rgb']=[int(abs(z[k][0].astype('i2')-v).max()) for k,v in zip(('head','left_wrist','right_wrist'),rgb)]
        f=out/path.name
        np.savez_compressed(f,rgb=rgb,state=state,actions=action,task=text)
        rows.append(dict(key=key,seed=seed,contact=bits,mm=r['mm'],rise=r['rise'],n=len(act),error=dif,
                         sha256=hashlib.sha256(f.read_bytes()).hexdigest(),**extra))
    assert len(set(r['seed'] for r in rows))==len(rows)==12
    result=dict(rows=rows,held_skipped=13,steps=50,cut=100,heldout=sorted(hold))
    (here/'bank148.json').write_text(json.dumps(result,indent=1)+'\n')
    print('built',len(rows),[x['max_rgb']for x in rows if 'max_rgb'in x],flush=True)
if __name__=='__main__':build()
