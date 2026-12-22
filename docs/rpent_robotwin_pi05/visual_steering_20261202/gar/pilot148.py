"""Independent replays at the first decision; all actions are from that observation."""
import os,json,sys
from pathlib import Path
import numpy as np
m=Path(__file__).resolve().parent
root=Path(sys.argv[1])
sys.path.insert(0,str(root.parent/'eval148'))
from verify148 import early,verdict,simulate
from reactive142 import Preview
from cabinet_preview75 import api
def load(f):return json.loads(f.read_bytes())
def cases():
    labels={(c['step'],c['mode']):root/'rollouts'/c['label']/'formal/A'for c in load(root/'candidates-all.json')}
    for step in [48000,50000,45000]:
        for d in sorted(labels[step,'reactive'].glob('seed-*')):
            seed=int(d.name[5:])
            rows=list(map(json.loads,(d/'reaction.jsonl').read_bytes().splitlines()))
            intervened=[r for r in rows if r['outcome']in ('regenerated','reobserved')]
            if step==48000 and seed in (871,1242):yield (step,seed,100,'earlier',d,labels[step,'guided-k0']/d.name)
            first=set()
            for row in intervened:
                route=row['decision']['route']
                if route in first:continue
                first.add(route)
                if route=='regrasp' or step==48000 and row is intervened[0] and route=='place':
                    yield step,seed,row['start'],route,d,labels[step,'guided-k0']/d.name
def cmd(folder,t):
    with np.load(folder/f'input-{t:04d}.npz')as a:return a['actions'][:50].astype(float)
def play(c,sim):
    step,seed,t,route,d,a=c
    with np.load(d/'executed142.npz')as f:
        past=f['issued14'][:t].astype(float)
        xyz=np.r_[f['object_xyz'][t-1],f['drawer_xyz'][t-1]]
    x=Preview(sim,seed)
    r=dict(step=step,seed=seed,t=t,route=route)
    if route=='earlier':
        reply=x.plan(past,xyz,cmd(a,t))
        return dict(r,decision=reply['decision'],goals=[k['role'] for k in reply['goals']])
    with np.load(a/'executed142.npz')as f:
        same=np.array_equal(f['issued14'][:t],past)
    if same and (a/f'input-{t:04d}.npz').exists():original=cmd(a,t)
    elif (d/f'proposal-{t:04d}.npy').exists():original=np.load(d/f'proposal-{t:04d}.npy')
    else:original=None
    if original is not None:
        base=simulate(x,past,xyz,original)
        r.update(base=base,first=verdict(route,base))
    r['alt']=simulate(x,past,xyz,cmd(d,t))
    r['choice']=verdict(route,r.get('base',{}),r['alt'])
    return r
def release(sim):
    d=next(r for r in root.glob('rollouts/*guided-k0-48000-*/formal/A/seed-572'))
    with np.load(d/'executed142.npz')as f:
        past=f['issued14'][:241].astype(float)
        pos=np.r_[f['object_xyz'][240],f['drawer_xyz'][240]]
    pairs=[]
    for a in load(m/'obs147.json')['rows']:
        x=Preview(sim,572)
        v=simulate(x,past,pos,np.array(a['no']))
        choice=verdict('release',v)
        if choice=='compare':
            v=simulate(x,past,pos,np.array(a['same']))
            choice=verdict('release',{},v)
        pairs.append(dict(rng=a['rng'],choice=choice,metrics=v))
    return dict(seed=572,paired=pairs)
def audit():
    paths=list((m/'contacts148').glob('test-*.npy'))
    out={}
    for p in paths:
        z=np.load(p)
        w=np.zeros((len(z),19));w[:,:14]=z[:,:14];w[:,17]=z[:,14]
        hit=early(w[:101],w[101:151])
        if hit:out[p.stem]=hit
    assert len(paths)==192
    return dict(episodes=192,early=out)
if __name__=='__main__':
    import contextlib,io,gc
    i=int(sys.argv[2]);n=int(sys.argv[3])
    sim=api()
    jobs=list(cases())
    buf=[]
    with (m/f'pilot148-{i}.jsonl').open('w')as out:
        if i==0:buf.append(audit())
        if i==1:
            with contextlib.redirect_stdout(io.StringIO()):buf.append(release(sim))
        for c in jobs[i::n]:
            with contextlib.redirect_stdout(io.StringIO()):buf.append(play(c,sim))
            for j in buf:
                print(json.dumps(j,default=lambda x:x.item()),file=out,flush=True)
            print('pilot',c[:4],flush=True);buf=[];gc.collect()
        for j in buf:print(json.dumps(j),file=out,flush=True)
    os._exit(0)
