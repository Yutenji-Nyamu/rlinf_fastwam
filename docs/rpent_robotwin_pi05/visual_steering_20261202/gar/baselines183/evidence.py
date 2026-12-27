"""Produce a portable proof from a completed model episode, excluding all heavy arrays."""
from pathlib import Path
import json,sys,hashlib
import numpy as np
from rtcase import TASK,BANK_SHA
from xpolicy import decode

def sha(path):
    with Path(path).open('rb') as fd:
        h=hashlib.sha256()
        while buf:=fd.read(1<<20):h.update(buf)
        return h.hexdigest()
def score(row,reset):
    x=row[40:43];tray=row[43:46];dz=x[2]-reset[42]
    grip=row[6]if reset[40]<0 else row[13]
    ok=bool(max(abs(x[:2]-tray[:2]))<.05 and .007<dz<.12 and grip>.8)
    return dict(xy_mm=((x-tray)[:2]*1000).round(2).tolist(),dz_mm=round(float(dz)*1000,2),
        grip=round(float(grip),4),drawer_moved_mm=round(float(reset[44]-row[44])*1000,2),success=ok)

def controls_again(root,events,info,a,keys):
    from types import SimpleNamespace
    from arm183 import Chain
    from command183 import parse_delta,parse_code,pear_call,fast_call
    from oralive import controls
    keys.append('kinematics.npz')
    kin=np.load(root/'kinematics.npz')
    arms=[Chain(kin,i) for i in range(2)]
    ep=SimpleNamespace(arms=arms,q=a['diagnostic'][0,:14].reshape(2,7).astype(float))
    actions=a['actions'];name=info['model'];computed=[]
    def accept(tape):
        for row in tape[:len(actions)-len(computed)]:
            ep.q=np.asarray(row).reshape(2,7).copy()
            computed.append(ep.q.flatten())
    if name=='ora':
        delayed=info['mode']=='offset'
        last=None
        for r in events:
            if delayed:
                ok=last if last is not None else np.tile(ep.q.ravel(),(5,1))
                if last is not None:accept(ok)
            assert len(computed)==r['apply']
            tape,_,_=controls(ep,np.load(root/("pred%03d.npz"%r["turn"]))['raw'])
            if not delayed:accept(tape)
            elif last is None:accept(ok)
            last=tape
        if delayed and last is not None and len(computed)<len(actions):accept(last)
    elif name in ('pear','fast'):
        speed=json.loads((root/'setup.json').read_bytes())['speed']
        for r in events:
            assert r['start']==len(computed)
            value=r['info']['answer']
            used=r['commands']
            if used:
                command=parse_code(value)if name=='fast'else[parse_delta(value)]
                if name=='fast':command=[c for c in command if c[2].get('dry_run',False) is not True]
                assert json.loads(json.dumps(command[:len(used)]))==used
            for cmd in used:
                if name=='fast':
                    method,args,kwargs=cmd
                    if method in ('look','state'):continue
                    accept(fast_call(arms,ep.q,method,*args,**kwargs,speed=speed))
                else:accept(pear_call(arms,ep.q,np.asarray(r['state']),cmd,speed))
            assert len(computed)==r['step']
    assert len(actions)==len(computed)
    np.testing.assert_allclose(actions,np.stack(computed),rtol=0,atol=1e-6)

def audit(root,bank):
    info=json.loads((root/'result.json').read_bytes())
    name=info['model'];n=info['n']
    assert name in ('xvla','pear','fast','ora') and n>0
    row=bank['by_seed'][str(info['seed'])]
    assert info['scene_bank']==bank['sha256']==BANK_SHA and info['task']==TASK
    assert info['bank_text']==row['text']
    a=np.load(root/'control.npz')
    acts=a['actions'];trace=a['diagnostic']
    assert acts.shape==(n,16 if name=='xvla'else 14)and trace.shape==(n+1,48)
    assert np.allclose(trace[0,40:46].reshape(2,3),row['initial_xyz'],rtol=0,atol=.002)
    assert np.isfinite(acts).all()and np.isfinite(trace).all()
    final=score(trace[-1],trace[0]);settled=score(a['post'],trace[0])
    assert info['at_end']==final['success'] and info['stable']==settled['success']
    photos=np.load(root/'rgb.npz')
    index=photos['index']if 'index'in photos.files else np.arange(n+1)
    rgb=photos['rgb']
    assert rgb.shape[0]==info['frames']==len(index)and rgb.shape[1]==3
    keys=['result.json','control.npz','rgb.npz']
    if name=='xvla':
        raw=[]
        for i,r in enumerate(info['calls']):
            stem=f'chunk{i:02d}';keys.extend([stem+'.input.npz',stem+'.output.npz'])
            p=np.load(root/keys[-1])
            assert np.array_equal(rgb[r['start']],np.load(root/keys[-2])['rgb'])
            restored=decode(p['raw'])
            assert np.allclose(restored,p['action'],atol=2e-6)
            raw.extend(restored)
        assert np.allclose(acts,np.array(raw[:n]),atol=2e-6)
        calls=len(info['calls'])
    else:
        events=[json.loads(x)for x in (root/'events.jsonl').read_text().splitlines()]
        assert events
        keys.append('events.jsonl')
        if (root/'kinematics.npz').exists():controls_again(root,events,info,a,keys)
        calls=len(events)
        if name=='ora':
            for y in events:
                path=f"pred{y['turn']:03d}.npz"
                pred=np.load(root/path);keys.extend([path,'obs%03d.npz'%y['turn']])
                assert np.array_equal(pred['ids'],pred['scores'].argmax(-1))
                observation=np.load(root/('obs%03d.npz'%y['turn']))
                idx=np.flatnonzero(index==y['observed'])
                assert len(idx)==1 and np.array_equal(rgb[idx[0]],observation['rgb'])
                assert np.allclose(observation['tcp'][:,:7],trace[y['observed'],26:40].reshape(2,7),atol=1e-6,rtol=0)
                assert np.array_equal(pred['ids'],y['policy']['ids'])
        else:
            keys.append('setup.json');keys.extend(f.name for f in root.glob('view*.npz'))
            for record in events:
                path=root/('view%02d.npz'%record['turn'])
                if info.get('live_views') or record['turn']==0:
                    loc=np.flatnonzero(index==record['start'])
                    assert len(loc)==1 and np.array_equal(rgb[loc[0]],np.load(path)['rgb'])
            assert sum(len(x['commands'])for x in events)==info['commands']
            assert info['commands']>0
    manifest=''.join(f'{k} {sha(root/k)}\n'for k in sorted(keys))
    return dict(model=name,seed=info['seed'],bank=info['scene_bank'],task=info['task'],text=info['bank_text'],
       overlap=info['training_overlap'],instruction=info.get('text',info['bank_text']),
       mode=info.get('mode',info.get('instruction')),tuned=info.get('tuned',False),
       live_cameras=info.get('live_views',True),snapshots=len(index),continuous=len(index)==n+1,
       calls=calls,steps=n,official=info['success'],**{k:info[k] for k in ('rig','training_cases','head_hash')if k in info},at_end=final,after_200=settled,
       source_digest=hashlib.sha256(manifest.encode()).hexdigest(),control_sha256=sha(root/'control.npz'))
if __name__=='__main__':
    bank=json.loads(Path(sys.argv[1]).read_bytes())
    for folder in sys.argv[2:]:print(json.dumps(audit(Path(folder),bank)))
