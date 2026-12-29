"""Read-only paired checks of observations, model outputs and executed prefixes."""
from pathlib import Path
import json,sys
H=Path(sys.argv[1])
def read(p):
    return json.loads(p.read_bytes()) if p.is_file() else {}
def tail(p,n):
    return p.read_bytes()[-n:].decode(errors='replace')
import numpy as np,hashlib
rows=[]
for folder in sorted((H/'co186').glob('*/*/run.log')):
 out=folder.parent; step=int(out.parent.name)
 done=read(out/'result.json')
 hist=done.get('history') or read(out/'trace.json')
 if not hist:continue
 if not done and 'no accepted version' not in tail(folder,240):continue
 seed=hist[0]['request']['seed']
 base=H/f'mid182/autonomous/100000/0/5/{seed}' if step==100000 else out.parent/f'auto{seed}'
 if not(base/'result.json').exists():continue
 if step==100000:
    b=np.load(base/'tape.npz'); acts=b['raw'];imgs=b['images'];u=b['commands'];w=b['world']
 else:
    b=np.load(base/'executed.npz'); u=b['commands'];w=b['world']
    acts=[np.load(t)for t in sorted(base.glob('action-*.npy'))];imgs=None
 h0=read(base/'result.json')
 row=dict(step=step,trial=out.name,seed=seed,autonomous=dict(success=h0['success'],steps=h0['steps']),status='scored' if done else 'no_accept_at_limit',steps=done.get('steps',hist[-1]['start']),calls=len(hist)if not done else done.get('calls'),success=done.get('success'),hold=done.get('hold'),wall=done.get('wall'),reviews=[])
 row['net_s']=sum(x['net'] for x in hist)
 row['model_s']=sum(x.get('review',{}).get('seconds',0) for x in hist)
 for i,h in enumerate(hist):
    if not h.get('review'):continue
    v=np.load(out/f'view-{i:03d}/visible.npz')
    pred=v['proposal']
    a=h['review']
    r=dict(start=h['start'],version=h['version'],noise=h['request']['noise_seed'],hash=h['action_hash'],review={k:a[k]for k in ('decision','edits','model','seconds','note')})
    if h['call']<=len(acts):
        r['identical_action_to_auto']=np.array_equal(pred,acts[h['call']-1])
        if imgs is not None:r['identical_input_rgb_to_auto']=np.array_equal(v['rgb'],imgs[h['call']-1])
    def gap(e):
        arm=0 if e['arm']=='left'else 1
        j=e['slot']-1
        return [e['slot'],round(float(pred[j,7*arm+6]),5),round(float(pred[min(159,j+6),7*arm+6]),5)]
    r['requested_opening_readback']=[gap(e) for e in a['edits'] if 'opening'in e]
    if h['version']>1:r['previous_opening_readback']=[gap(e) for e in hist[i-1]['review']['edits'] if 'opening'in e]
    row['reviews'].append(r)
 if done:
    b=np.load(out/'executed.npz')
    row['matched_first_160_commands']=np.array_equal(b['commands'][:160],u[:160])
    row['max_first_160_world_delta_m']=float(np.abs(b['world'][:161]-w[:161]).max())
    row['end_xy_difference_mm']=np.round((b['world'][-1,0,:2]-b['world'][-1,1,:2])*1000,3).tolist()
    row['steps_through_success']=len(b['commands'])
 rows.append(row)
print(json.dumps(rows,ensure_ascii=False,allow_nan=False))
