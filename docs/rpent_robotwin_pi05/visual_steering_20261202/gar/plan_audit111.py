"""Capture the pre-action guide at each decision in the frozen center controller."""
import json
import sys
from pathlib import Path
import numpy as np
import chain109
from chain109 import episode, inputs, ObjectRGB
from chain110 import Carry, grasp_pose


class Capture(Carry):
    runs = []
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.records=[]
        self.commands=[]
        self.runs.append(self)

    def check(self,obs):
        last=self.knots
        was_open=self.open
        super().check(obs)
        if not self.i or last is not self.knots or was_open!=self.open or self.i-self.records[-1][0]>=50:
            kind='open' if self.open is not None else 'start' if not self.i else self.reason or 'continue'
            # An endpoint of the currently available proposal, never a future observed state.
            self.records.append((self.i,kind,self.draft(50),self.guide((3,0,0,0))))

    def step(self,obs):
        act=super().step(obs)
        self.commands.append(act.copy())
        return act

    def audit(self,accepted):
        actions=np.stack(self.commands)
        assert accepted.shape==actions.shape
        rows=[]
        for j,(start,kind,proposal,(values,known)) in enumerate(self.records):
            stop=self.records[j+1][0] if j+1<len(self.records) else len(actions)
            future=actions[start:start+50]
            n=len(future)
            cut=stop-start
            used=known[:n]
            diff=np.abs(proposal[:n]-future)
            err=np.abs(values[:n]-future)
            actual=np.abs(actions[start:stop]-accepted[start:stop])
            align=np.abs(values[:cut]-accepted[start:stop])
            assert np.array_equal(values[known],proposal[known])
            rows.append(dict(begin=start,kind=kind,length=n,valid=cut,
                changed_arm=bool(np.any(diff[:,:6]>1e-6)),
                changed_jaw=bool(np.any(diff[:,6]>1e-6)),
                conflict=bool(np.any(err[used]>1e-6)),
                prefix_error=float(diff[:cut].max()),
                known_error=float(err[:cut][used[:cut]].max(initial=0)),
                target_error=float(actual.max(initial=0)),
                target_error_arm=float(actual[:,:6].max(initial=0)),
                target_error_grip=float(actual[:,6].max(initial=0)),
                target_guide_error=float(align[used[:cut]].max(initial=0)),
                points=int(known[:cut,0].sum())))
        return rows


def run(z,ref,part,count):
    path=z.parents[1]/"ops/cabinet_cpu_replay.py"
    api=dict(__name__="__main__",__file__=str(path))
    exec(compile(path.read_text().split('if __name__=="__main__":')[0],str(path),"exec"),api)
    api["enable"]()
    bank=json.loads((z.parents[1]/"public/cabinet-train-origin192-v1.json").read_bytes())
    calibration=json.loads((Path(__import__('chain109').__file__).parent/'vision107.json').read_bytes())['calibration']
    dest=api['EVALUATION']/'cabinet-placement75-early-36000-cabinet-train-origin192-v1/formal/A'
    samples=list(inputs(dest))
    finder=ObjectRGB.fit([h for _,h,_,_ in samples[:32]])
    results=[]
    accepted=[]
    observe=chain109.observe
    def capture(*args,**kwargs):
        obs=observe(*args,**kwargs)
        accepted.append(obs['q'].copy())
        return obs
    chain109.observe=capture
    for seed,image,camera,_ in samples[part::count]:
        pose=grasp_pose(image,camera,finder)
        Capture.runs.clear()
        accepted.clear()
        row=episode(api,seed,pose,ref,bank['by_seed']['0']['initial_xyz'][1][0],
                    dest/f'seed-{seed}',calibration,'lift',Capture)
        if len(Capture.runs)==1:
            row["cuts"]=Capture.runs[0].audit(np.stack(accepted[1:]))
        results.append(row)
    chain109.observe=observe
    return results


if __name__=="__main__":
    print("AUDIT="+json.dumps(run(Path(sys.argv[1]),json.load(sys.stdin),int(sys.argv[2]),int(sys.argv[3]))))
