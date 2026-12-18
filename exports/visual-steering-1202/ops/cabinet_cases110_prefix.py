"""Compare actual executed action prefixes with logged inputs and states."""
import hashlib
import json
from pathlib import Path
import numpy as np

OLD='cabinet-joint93-early-36000-36000-36000-cabinet-train-origin192-v1'
BEST='cabinet-joint93-mix108b-36000-40000-34500-cabinet-train-origin192-v1'
CUTS={70:[37],819:[50,51],892:[135,137,248],964:[37]}


def read(path):
    return json.loads(path.read_bytes())


def common(a,b):
    n=min(len(a),len(b))
    mismatch=np.flatnonzero(np.any(a[:n]!=b[:n],axis=1))
    return n if not len(mismatch) else int(mismatch[0])


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def record(folder):
    pieces=[]
    images=[]
    for x in map(json.loads,(folder/'chunks.jsonl').read_text().splitlines()):
        s,e=x['start'],x['end']
        with np.load(folder/f'input-{s:04}.npz') as f:
            pieces.append(f['actions'][:e-s])
            images.append((s,digest(f['head']),digest(f['model_head']),digest(f['wrists']),digest(f['state'])))
    actions=np.vstack(pieces)
    with np.load(folder/'scorer.npz')as f:
        states=f['step_xyz_tcp_grip_qpos']
    contacts=np.array(read(folder/'slot-events.json')['contacts'])
    assert len(actions)==len(states)==len(contacts) and actions.shape[1]==14
    return actions,states,contacts,images


def audit(root,previous=OLD):
    out={}
    for seed,cuts in (CUTS if previous==OLD else {877:[35],**CUTS}).items():
        src,dst=[root/tag/'formal/A'/f'seed-{seed}' for tag in (previous,BEST)]
        a,s,c,i=record(src)
        b,t,d,j=record(dst)
        info=dict(action_equal_steps=common(a,b),observed_equal_steps=common(s,t),
                  contacts_equal_steps=common(c,d),segments=[])
        for cut in cuts:
            source=[x for x in i if x[0]<cut]
            actual=[x for x in j if x[0]<cut]
            info['segments'].append(dict(cut=cut, action_sha256_old=digest(a[:cut]), action_sha256_best=digest(b[:cut]),
                max_diff=float(np.max(abs(a[:cut]-b[:cut]))), same_observations=source==actual, imagesets=len(actual),
                identical_states=bool(np.array_equal(s[:cut],t[:cut])), identical_contacts=bool(np.array_equal(c[:cut],d[:cut]))))
        out[seed]=info
    return dict(before=previous,current=BEST,paired=out)


if __name__=='__main__':
    import sys
    mix_a='cabinet-joint93-mix108a-36000-40000-40000-cabinet-train-origin192-v1'
    print(json.dumps([audit(Path(sys.argv[1]),v)for v in (OLD,mix_a)],ensure_ascii=False,indent=2))
