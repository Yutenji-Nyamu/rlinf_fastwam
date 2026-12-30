"""CPU cost of the existing checks and a resume-only comparison against a previously verified digest."""
from pathlib import Path
import os,sys,time,json,statistics
R=Path(__file__).resolve().parent
BASE=R.parents[4]
sys.path.insert(0,str(BASE/'training'))
import gar_checkpoint125 as ck
import torch
def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    torch.set_num_threads(1)
    out=Path('/data')/Path.home().name/'models/cabinet-clean-192/gar187-five'
    step=json.loads((out/'retention118.json').read_bytes())['latest']
    d=out/'checkpoints'/('global_step_'+str(step))
    p=json.loads((d/'size_policy.json').read_bytes())
    assert (d/'size_complete.json').is_file()and p['step']==step
    b=torch.load(d/ck.WEIGHTS,map_location='cpu',weights_only=True)
    keys=ck._scope(b['keys'],b['expert'],p['gar_guided'])
    assert len(keys)==604 and b['step']==step
    model=dict(ck._frozen(p['base_model'],keys))
    model.update(b['expert'])
    model={k:model[k]for k in b['keys']}
    def run_digests(model,z):
        actual=ck.fingerprint({k:model[k]for k in keys})
        if actual!=b['frozen_sha256']:raise ValueError('changed frozen tensor')
        return ck.pack(model,z,actual)
    results=[]
    for routine in [ck.pack,run_digests,run_digests,ck.pack]:
        start=time.perf_counter()
        payload=routine(model,p)
        elapsed=time.perf_counter()-start
        assert payload['keys']==b['keys'] and payload['frozen_sha256']==b['frozen_sha256']
        assert all(payload['expert'][k] is b['expert'][k]for k in b['expert'])
        results.append(round(elapsed,4))
        print(step,routine.__name__,elapsed,flush=True)
    # Isolated changed tensor, no mutation of the checkpoint.
    alt=dict(model);k=min(keys,key=lambda k:model[k].numel())
    alt[k]=model[k].clone()
    alt[k].view(-1)[0]+=1
    try:run_digests(alt,p)
    except ValueError:pass
    else:raise AssertionError('changed tensor accepted')
    return dict(step=step,frozen=len(keys),trainable=len(b['expert']),seconds_ABBA=results,changed_tensor_rejected=True,
                time_saved=round(statistics.mean([results[0],results[3]])-statistics.mean(results[1:3]),4))
if __name__=='__main__':
    info=run()
    (R/'packcost187.json').write_text(json.dumps(info))
    print(info)
