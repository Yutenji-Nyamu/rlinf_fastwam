"""Replay-free compatibility check for cuRobo ordered waypoint inputs. No trajectory solver."""
from collections import Counter
from pathlib import Path
import json
import numpy as np

# Reproduce SplineLayout for cubic, 4 interpolation steps, as of NVIDIA 6ff3042.
def layout(knots,n=160):
    horizon=(knots+3+1)*4+1
    intervals=horizon-9
    out=dict(knots=knots,native_states=horizon,active_intervals=intervals)
    if n>intervals:return out|dict(accepted=False)
    idx=np.array([4+round(i*intervals/n) for i in range(n+1)])
    assert idx[-1]==horizon-5 and len(set(idx))==n+1
    return out|dict(accepted=True,spacing=dict(Counter(map(int,np.diff(idx)))))

def audit(files):
    stat=Counter()
    seams=[]
    lengths=[]
    for path in files:
        r=json.loads(path.with_name('result.json').read_bytes())
        with np.load(path) as z:
            commands=z['commands'].reshape(-1,2,8)
            q=z['states'][:,14:26]
            inputs=z['inputs16'].reshape(-1,2,8)
            n=len(commands)
            assert r['complete'] and n==r['steps'] and len(q)==n+1
            assert np.isfinite(commands).all() and np.isfinite(q).all()
            assert np.allclose(np.linalg.norm(commands[:,:,3:7],axis=-1),1,atol=.002)
            start=[x['start'] for x in r['calls']]
            assert start==list(range(0,n,160)) and len(start)==len(inputs)
            stat.update(episodes=1,commands=n,plans=r['planner']['solved'])
            for i,j in zip(start,start[1:]+[n]):
                if i:
                    seams.append(float(np.degrees(np.max(np.abs(q[i]-q[i-1])))))
                lengths.append(j-i)
                # Split candidate at each opening/closing transition, requiring fresh observation.
                grip=commands[i:j,:,7]>0
                num=int(np.any(grip[1:]!=grip[:-1],axis=1).sum())
                stat.update(blocks=1,full=int(j-i==160),internal_grip_changes=num,
                            multi_event=int(num>=2),split_spans=1+num)
    return dict(stat,median_commands=float(np.median(lengths)),moving_boundary_count=len(seams),
        prior_step_joint_change_gt_0p1deg=sum(x>.1 for x in seams),
        median_prior_step_joint_change_deg=float(np.median(seams)) if seams else None)

def main():
    root=Path(__file__).resolve().parents[3]/'handoff182/poolplus186/full/x186/eval/step-050000/scores/autonomous'
    files=[sorted((root/str(t)/'5').glob('*/tape.npz'))for t in range(5)]
    assert [len(x)for x in files]==[48]*5
    return dict(layout=[layout(k)for k in [16,38,64]],tasks=[audit(x) for x in files],all=audit(sum(files,[])))
if __name__=='__main__':print(json.dumps(main()))
