"""Join the server's prompt routes with policy inputs and abrupt context changes."""
import base64, json, io
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image
from size_slot2_pair_review import review

def read(p):
    return json.loads(p.read_bytes())

def lines(p):
    return [json.loads(l) for l in p.read_bytes().splitlines()]

def photo(path, t):
    if t is None:
        im=Image.open(path/'final.png').convert('RGB')
    else:
        with np.load(path/f'input-{t:04}.npz') as z:
            im=Image.fromarray(z['head'])
    im.thumbnail((340,255))
    b=io.BytesIO()
    im.save(b,format="JPEG",quality=87)
    return 'data:image/jpeg;base64,'+base64.b64encode(b.getvalue()).decode()

def render(reference,routed,target,report):
    stats=review(reference,routed)
    requests={(r['seed'],r['noise_seed']):r['prompt_route'] for f in routed.glob('batches-g*.jsonl') for l in lines(f) for r in l['requests']}
    routes=Counter()
    unique=Counter()
    rows=[]
    chunks=0
    for folder in sorted(routed.glob('seed-*'),key=lambda x:int(x.name[5:])):
        seed=int(folder.name[5:])
        left=reference/folder.name
        first=lines(left/'chunks.jsonl')
        calls=lines(folder/'chunks.jsonl')
        events=read(folder/'slot-events.json')['events']
        assert first[0]['noise_seed']==calls[0]['noise_seed']
        transitions=[e for e in events if e['kind']=='route']
        for c in calls:
            assert c['route']==requests[seed,c['noise_seed']]
            routes['+'.join(c['route'])]+=1
            chunks+=1
        for e in transitions:
            if e['step']<calls[-1]['end']:
                c=next(c for c in calls if c['start']==e['step'])
                assert c['route']==(['subtask_'+e['active'],'task'] if e['active'] else ['task'])
        f=read(left/'result.json');g=read(folder/'result.json')
        if f['native_success']==g['native_success']:continue
        prefix='lost' if f['native_success'] else 'won'
        unique[prefix+'_last_'+calls[-1]['route'][0]]+=1
        unique[prefix+'_forward_'+str(len({e['object'] for e in events if e['kind']=='placed'}))]+=1
        if any(e['kind']=='revoked' for e in events):unique[prefix+'_rollback']+=1
        with np.load(left/'input-0000.npz') as i, np.load(folder/'input-0000.npz') as j:
            if all(np.array_equal(i[k],j[k]) for k in ('head','state','wrists')):unique['same_initial']+=1
            if not np.array_equal(i['actions'],j['actions']):unique['different_first_action_chunk']+=1
        pair=[]
        for base,logs,out in [(left,first,f),(folder,calls,g)]:
            with np.load(base/'scorer.npz') as z:
                xyz=z['step_xyz_tcp_grip_qpos'][:,1:10].reshape(-1,3,3)
            height=xyz[:,:,2]-xyz[0,:,2]
            lifted=[int(np.argmax(h>.025))+1 if np.any(h>.025) else None for h in height.T]
            if not out['native_success']:
                unique[prefix+'_lifted_'+str(sum(t is not None for t in lifted))]+=1
            frames=[dict(t=c['start'],slot=c.get('route',['task'])[0],src=photo(base,c['start'])) for c in logs]
            frames.append(dict(t=out['steps'],slot='end',src=photo(base,None)))
            pair.append(dict(win=out['native_success'],lift=lifted,diff=np.round(1000*np.diff(xyz[-1,:,:2],axis=0),2).tolist(),frames=frames))
        rows.append(dict(seed=seed,events=events,pair=pair,goal=g['goal']))
    stats.update(routes=dict(routes),matched=chunks,request_keys=len(requests),discordant=dict(unique))
    report.write_text(json.dumps(stats,indent=2)+'\n')
    target.write_text(json.dumps(rows,separators=(',',':')))
    print(json.dumps(stats)[-780:],len(rows),target.stat().st_size)

if __name__=='__main__':
    from size_runtime import B,EVALUATION
    def folder(key):
        return EVALUATION/(key+'-train-origin192-v1')/'formal/A'
    render(folder('prompt-task-256-cspd-adamw-step-50000'),folder('slot2-privileged-final'),
           B/'public/paired-review41-local.json',B/'public/sorting-decisions-1212.json')
