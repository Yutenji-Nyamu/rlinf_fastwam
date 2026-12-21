"""Current-state checks on archived RoboTwin GAR rollouts. No scoring changes."""
from collections import Counter
from pathlib import Path
import json, sys
import numpy as np


def watch(prefix, origin, threshold=.050):
    """Only access sensors at the current decision boundary. Distances in m."""
    state = prefix[-1]
    step = int(state[0])
    if step not in (50,100,150,200):
        raise ValueError(step)
    separation = np.linalg.norm(state[1:3]-state[7:9])
    if separation > threshold:
        return 'relocalize'
    if step==200:
        if origin[1][1]-state[5]<.125:
            return 'inspect_drawer'
        if state[3]-origin[0][2]<.08:
            return 'check_lift'
    return 'continue'


def before_release(trial, track):
    # Check a proposal before execution. Only use the previous measured state.
    for start in (200,250,300,350,400,450,500,550,600,650):
        if start>=len(track):
            break
        with np.load(trial/f'input-{start:04}.npz',allow_pickle=False) as saved:
            raw=saved['actions'][:min(50,len(track)-start),6]
        index=np.flatnonzero(raw>.05)
        if len(index):
            step=start+int(index[0])
            state=track[step-1]
            dx,dy=state[1:3]-state[4:6]
            return step+1,float(max(abs(dx),abs(dy)))
    return None,0.


def read(path):
    return json.loads(path.read_bytes())


def scan(root):
    root = root/'guided-selection'
    counters = {}
    for spec in read(root/'candidates.json'):
        checkpoint, k = spec['step'],spec['budget']
        group = f'{checkpoint}-{k}'
        base = root/'rollouts'/spec['label']/'formal/A'
        trials = sorted(base.glob('seed-*'))
        assert len(trials)==192
        for trial in trials:
            origin=read(trial/'initial.json')['xyz']
            with np.load(trial/'scorer.npz',allow_pickle=False) as data:
                s=data['step_xyz_tcp_grip_qpos']
            assert len(s)>=200 and np.array_equal(s[:200,0],np.arange(1,201))
            alerts = {str(step):watch(s[:step],origin) for step in (50,100,150,200)}
            for mm in (40,60):
                alerts['100_at_'+str(mm)]=watch(s[:100],origin,mm/1000.)
            shift_100=np.linalg.norm(s[99,1:3]-origin[0][:2])
            alerts['object_shift_50mm']='relocalize' if shift_100>.05 else 'continue'
            first,distance=before_release(trial,s)
            for mm in (50,60,80):
                alerts['opening_'+str(mm)]='inspect' if distance>mm/1000 else 'continue'
            alerts['either']='inspect' if distance>.06 or alerts['100']=='relocalize' else 'continue'
            # Only the following evaluation reads any future outcomes.
            label='success' if read(trial/'result.json')['native_success'] else 'failed'
            actions=[json.loads(l) for l in (trial/'chunks.jsonl').read_bytes().splitlines()]
            if label=='success' and distance>.06:
                # Disclose why an off-center alert might still have succeeded.
                trace = {}
                for n in sorted({first-1,first,250,251,255,260,265,270,275,len(s)}):
                    if n<=len(s):
                        w=s[n-1]
                        trace[str(n)] = [round(float(w[1]-w[4])*1000,1),round(float(w[3]-origin[0][2])*1000,1),round(float(w[13]),3)]
                counters.setdefault('false_positive',{})[group+'_'+trial.name]=trace
            for split in ('all',group,'discovery' if checkpoint==44000 and k in (0,4) else 'other_13'):
                d=counters.setdefault(split,Counter())
                d[label]+=1
                if split==group and distance>.06 and (label=='success' or (checkpoint==44000 and k==0)):
                    d[f'opening_{label}_{trial.name}_tick']=first
                    d[f'opening_{label}_{trial.name}_max_axis_mm']=round(distance*1000,1)
                for tick,op in alerts.items():
                    if op!='continue':
                        d[f'{tick}:{op}:{label}']+=1
                if alerts['100']=='relocalize':
                    d['100_to_200:'+alerts['200']+':'+label]+=1
                    choices=[g['role'] for c in actions if c['start']==100 for g in c['gar']['goals']]
                    d['next_handle_hint:'+str('align' in choices)]+=1
                    if checkpoint==44000 and k==4:
                        d['step100_'+trial.name]+=1
    return counters


if __name__=='__main__':
    print(json.dumps(scan(Path(sys.argv[1])),sort_keys=True))
