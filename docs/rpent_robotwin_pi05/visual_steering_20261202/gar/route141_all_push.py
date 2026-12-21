"""Before the first descent can push the object beyond the workspace."""
from pathlib import Path
import json,sys
import numpy as np


def strong_push(origin,first):
    delta=first-origin
    horizontal=np.linalg.norm(delta[:,:2],axis=1)
    if horizontal[-1]>.10:
        i=int(np.flatnonzero(horizontal>=.06)[0])
        if np.max(delta[:max(1,i),2])<=.05:
            return dict(reason='strong_push',route='prevent',first=0,cut=max(0,i+1-4))


def scan(folder):
    origin=np.array(json.loads((folder/'initial.json').read_bytes())['xyz'])[0]
    with np.load(folder/'scorer.npz',allow_pickle=False) as data:
        r=data['step_xyz_tcp_grip_qpos'][:50,1:4]
    ticket=strong_push(origin,r)
    if ticket:return dict(ticket=ticket,offset_mm=round(1000*float(np.linalg.norm(r[-1,:2]-origin[:2])),2))



def dropped(ticket,probe):
    """On a CPU preview the object flew away before release. Retry earlier."""
    return (ticket['route']=='prevent' and probe.get('opened') is None and
            probe.get('contact')==0 and probe.get('distance',0)>100)


def extras(scans,original):
    changes={}
    for s,group in scans.items():
        for n,event in group.items():
            k=s+'_'+n
            if k not in original:continue
            old=original[k]['alarm']
            if not old or old['first']>0:
                changes[k]=event['ticket']
    for k,v in original.items():
        if not v['alarm']:continue
        t=v['alarm']
        if dropped(t,v['probes'][-1]):
            changes[k]=dict(t,reason='earlier_clear',cut=max(t['first'],t['cut']-8))
    return changes


def plans(directory):
    rows=json.loads((directory/'route141_all.json').read_bytes())
    rows.update(json.loads((directory/'route141_all_ok.json').read_bytes()))
    return extras(json.loads((directory/'route141_all_push.json').read_bytes()),rows)

if __name__=='__main__':
    root=Path(sys.argv[1])/'guided-selection'
    for spec in json.loads((root/'candidates.json').read_bytes())[int(sys.argv[2])::int(sys.argv[3])]:
        d=root/'rollouts'/spec['label']/'formal/A'
        flags={}
        for f in sorted(d.glob('seed-*')):
            seed=f.name[5:]
            event=scan(f)
            if event:flags[seed]=event
        assert len(list(d.glob('seed-*')))==192
        key=str(spec['step'])+'_'+str(spec['budget'])
        print('C141 '+json.dumps([key,flags]),flush=True)
