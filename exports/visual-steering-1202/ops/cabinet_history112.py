"""Check untouched trajectories against the recorded phase and the live right-hand rule."""
from pathlib import Path
import json
import numpy as np
from cabinet_route112 import pull_alert, need_brake, OPEN_TRAVEL_M


def check(ev,observed):
    def read(p):return json.loads(p.read_bytes())
    counts={}
    for tag in sorted(ev.glob('cabinet-joint93-*-cabinet-train-origin192-v1')):
        hits=[]
        result=[]
        for r in sorted((tag/'formal/A').glob('seed-*/result.json')):
            f=r.parent
            verdict=read(r)
            seed=verdict['seed']
            result.append(verdict['native_success'])
            with np.load(f/'scorer.npz')as z:h=z['step_xyz_tcp_grip_qpos']
            log=read(f/'slot-events.json')
            bits=log['contacts']
            initial=read(f/'initial.json')['xyz']
            start_y=initial[1][1]
            changes=[]
            # Reuse the CPU result exclusively within its own snapshot.
            if 'mix108b' in tag.name:
                ref=observed[seed]
                if ref['risk']=='sweep':changes.append((ref['cut'],'sweep'))
            for e in log['events']:
                if e['kind']=='prevent' and need_brake('fall',bits[e['step']-1][0]):
                    changes.append((e['step'],'retreat'))
            allowed=np.zeros(len(h),bool)
            for ch in map(json.loads,(f/'chunks.jsonl').read_bytes().splitlines()):
                if ch['route']==['task']:allowed[ch['start']:ch['end']]=True
            closed_y=None
            had_open=False
            for i,row in enumerate(h):
                if closed_y is None and row[14]<.1:closed_y=row[11]
                had_open=had_open or start_y-row[5]>=OPEN_TRAVEL_M
                state=dict(left_gripper=row[13],right_gripper=row[14],right_tcp_pose=row[10:13])
                if allowed[i] and pull_alert(start_y,had_open,row[1:7].reshape(2,3),state,bits[i],closed_y):
                    changes.append((i+1,'reopen'))
                    break
            if changes:hits.append(dict(seed=seed,won=verdict['native_success'],first=min(changes)))
        counts[tag.name]=dict(n=len(result),wins=sum(result),hits=hits,
                              coverage='first_chunk_plus_live' if 'mix108b' in tag.name else 'live_only')
    return counts


if __name__=='__main__':
    import sys
    rows=json.loads(Path(sys.argv[2]).read_bytes())
    print(json.dumps(check(Path(sys.argv[1]),{x['seed']:x for x in rows})))
