"""After a rollout, compare the independently predicted FSQ IDs with the fitted episode.
This offline check also decodes each predicted command again using Ora's released codec.
"""
from pathlib import Path
import json,sys,hashlib
import numpy as np
from oracodec import OraCodec,recover,read

def compare(codec,test,reference,fit=None):
    info=read(test/'result.json')
    target=read(reference/'result.json')
    assert target['seed']==info['seed'] and target['model']=='none'
    assert info['model']=='ora' and target['stable'] and info['live_views']
    assert info['bank_text']==target['bank_text'] and info['scene_bank']==target['scene_bank']
    if fit is not None:
        stats=read(fit/'fit.json')
        assert info['tuned'] and info['training_cases']==stats['episodes']
        assert hashlib.sha256((fit/'policy.pt').read_bytes()).hexdigest()==info['head_hash']==stats['sha256']
    seen=[json.loads(x)for x in (test/'events.jsonl').read_text().splitlines()]
    with np.load(reference/'labels.npz') as f:
        labels=f['ids'];video=f['images'];states=f['states']
    best=[];err=[];gap=[];rgb_start=None;pose_start=None
    for i,row in enumerate(seen):
        assert i==row['turn']
        with np.load(test/('pred%03d.npz'%i)) as p,np.load(test/('obs%03d.npz'%i)) as q:
            tokens=p['ids'].reshape(1,5)
            assert np.array_equal(tokens.ravel(),p['scores'].argmax(-1))
            best.append(tokens[0])
            high=np.partition(p['scores'],-2,axis=-1)[:,-2:]
            gap.extend((high[:,1]-high[:,0]).tolist())
            raw=recover(q['tcp'][None,None],codec.decode(tokens))[0]
            err.append(float(np.max(np.abs(raw-p['raw']))))
            if i==0:
                rgb_start=bool(np.array_equal(video[0],q['rgb']))
                pose_start=float(np.max(np.abs(states[0]-q['tcp'])))
    assert max(err)<1e-6 and min(gap)>=0
    length=min(len(best),len(labels))
    matches=np.asarray(best)[:length]==labels[:length]
    outcome=dict(seed=info['seed'],tuned=info['tuned'],rig=info.get('rig','early'),mode=info['mode'],
        reference_windows=len(labels),model_windows=len(best),compared_windows=length,
        matching_symbols=int(matches.sum()),matching_windows=int(matches.all(-1).sum()),
        first_mismatch=int(np.flatnonzero(~matches.all(-1))[0]) if not matches.all() else None,
        min_top2_margin=min(gap),codec_max_error=max(err),
        initial_camera_equal=rgb_start,initial_tcp_difference=pose_start,
        steps=info['n'],success=info['success'],stable=info['stable'])
    if fit is not None:
        outcome.update(head_hash=stats['sha256'],training=stats['episodes'],rank=stats['rank'],
          parameters=stats['parameters'],training_symbols=stats['samples'],
          hits_before=stats['learning_curve'][0]['hits'],hits_after=stats['learning_curve'][-1]['hits'],
          min_fit_margin=stats['best_margin'])
    return outcome

if __name__=='__main__':
    codec=OraCodec(Path(sys.argv[1]))
    reports=[compare(codec,*[Path(arg)for arg in group]) for group in json.loads(sys.argv[3])]
    Path(sys.argv[2]).write_text(json.dumps(reports,indent=2))
    for report in reports:print(report,flush=True)
