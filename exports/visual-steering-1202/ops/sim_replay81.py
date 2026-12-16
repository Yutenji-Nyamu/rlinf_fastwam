"""Analyse existing GPU counterfactuals in the Dojo archives at the same world state.

Each counterfactual predicts again with the unmodified head image and the very
same wrist images, proprioception and noise. Compare only active rows. Also audit
the assumption that two nominally paired lanes remain in identical states.
"""
from pathlib import Path
import json,sys,time
import numpy as np
from PIL import Image
from sim_ipc80 import small
import hashlib

def read(f):
    return json.loads(f.read_bytes())


def stats(x):
    return dict(med=float(np.median(x)),mean=float(np.mean(x)),p95=float(np.percentile(x,95)),
        max=float(np.max(x)),n=len(x),over10=int((np.asarray(x)>10).sum()))


def delta(actions,anchor):
    d=actions-anchor
    a=d[:,:,[0,1,2,3,4,5,7,8,9,10,11,12]]
    return np.degrees(np.sqrt(np.mean(a*a,(1,2)))),np.abs(d[:,:,[6,13]]).max((1,2))


def key(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()[:20]


def run(d):
    d.mkdir()
    root=d.parents[1]
    dst=[];starts=[]
    for p in sorted(root.glob('accel6*/*/*/case/worker/input600.npz')):
        path=p.parent
        if not (path/'anchor600.npy').is_file():continue
        ids=read(path/'reset-audit.json')['layout_ids']
        counts=read(path/'progress.json')['counts']
        label='/'.join(path.relative_to(root).parts[:3])
        assert ids[:4]==ids[4:]
        folder=path.parents[3]
        choice=read(folder/'choice.json')['choice'] if (folder/'choice.json').exists() else None
        logs=path.parent/'policy.log'
        if logs.exists():
            pick=[l.split()[1]for l in logs.read_text(errors='replace').splitlines()if l.startswith('variant ')]
            if pick:choice=pick[-1]
        first=np.load(path/'act0.npy')
        assert np.array_equal(first[:4],first[4:])
        print(label,'choice',choice,flush=True)
        for t in range(0,701,50):
            if not (path/f'anchor{t}.npy').exists():continue
            acts=np.load(path/f'act{t}.npy')
            anchors=np.load(path/f'anchor{t}.npy')
            cand=np.load(path/f'candidate{t}.npy')
            with np.load(path/f'input{t}.npz')as f:
                h,w,st,lab=[f[k]for k in ('main','wrists','state','labels')]
                assert list(lab[:4])==list(lab[4:])
                if t>0:assert np.array_equal(acts[:4],anchors[:4])
                deg,grip=delta(acts,anchors)
                from_ref,_=delta(anchors[:4],anchors[4:])
                rn=small(h)
                cn=small(cand)
                for i in range(4,8):
                    if t==0 or t<counts[i]:
                        ph=f['physics'+str(i)]
                        starts.append(dict(source=label,layout=ids[i],lane=i,step=t,cmd=key(first[i]),state=key(st[i]),
                            physical=key(ph),pose=key(f['world'+str(i)]),view=key(f['view'][i-4]),head=key(h[i]),wrist=key(w[i]),label=key(lab[i]),
                            state_gap=float(abs(st[i]-st[i-4]).max()),head_pair_mae=float(abs(rn[i].astype(float)-rn[i-4]).mean()),
                            act_pair_rmse=float(from_ref[i-4])if t else None))
                    if not 0<t<counts[i]:continue
                    raw=h[i]
                    synthetic=cand[i-4]
                    action_vm=float(deg[i])
                    mae=float(abs(raw.astype('f')-synthetic).mean())
                    if mae==0:assert action_vm==0.
                    dst.append(dict(source=label,layout=ids[i],lane=i,step=t,choice=choice,mae=mae,
                        network_mae=float(abs(rn[i].astype('f')-cn[i-4]).mean()),
                        action_rms=action_vm,grip=float(grip[i]),natural_pair_rms=float(from_ref[i-4])))
        print('measured',stats([r['action_rms']for r in dst if r['source']==label]),flush=True)
    (d/'sources.json').write_text(json.dumps(dict(observations=dst,starts=starts)))


if __name__=='__main__':
    run(Path(sys.argv[1]))
