"""Compress only the live left-arm placement proposal. Keep the closed-loop checks."""
import json, sys
from pathlib import Path
import numpy as np
from nested import interpolate
from chain110 import Carry,grasp_pose
from chain109 import episode, inputs, ObjectRGB

class Guided(Carry):
    n = 1
    def step(self, obs):
        last=self.knots
        was_open=self.open
        self.check(obs)
        if not self.i or last is not self.knots or was_open!=self.open or self.i-self.start>=50:
            self.start=self.i
            plan=self.draft(50)
            _,mask=self.guide((self.n,0,0,0))
            anchors=np.r_[True,mask[:,0]]
            values=np.vstack([self.q[:6],plan[:,:6]])
            self.interp=interpolate(values[None],anchors[None])[0,1:]
            assert np.allclose(self.interp[anchors[1:]],plan[anchors[1:],:6])
        self.q=self.draft(1)[0]
        self.q[:6]=self.interp[self.i-self.start]
        self.i+=1
        return self.q.copy()


def test(z, ref, part, count, indices):
    path=z.parents[1]/"ops/cabinet_cpu_replay.py"
    api=dict(__name__="__main__",__file__=str(path))
    exec(compile(path.read_text().split('if __name__=="__main__":')[0],str(path),"exec"),api)
    api["enable"]()
    bank=json.loads((z.parents[1]/"public/cabinet-train-origin192-v1.json").read_bytes())
    calibration=json.loads((Path(__import__('chain109').__file__).parent/'vision107.json').read_bytes())['calibration']
    dest=api['EVALUATION']/'cabinet-placement75-early-36000-cabinet-train-origin192-v1/formal/A'
    samples=list(inputs(dest))
    finder=ObjectRGB.fit([h for _,h,_,_ in samples[:32]])
    out=[]
    for j in indices[part::count]:
        seed,image,camera,_=samples[j]
        pose=grasp_pose(image,camera,finder)
        for n in (1,2,3,5,50):
            Guided.n=n
            row=episode(api,seed,pose,ref,bank['by_seed']['0']['initial_xyz'][1][0],
                    dest/f'seed-{seed}',calibration,'lift',Guided)
            row['n']=n
            out.append(row)
    return out

if __name__=='__main__':
    print('AUDIT='+json.dumps(test(Path(sys.argv[1]),json.load(sys.stdin),int(sys.argv[2]),int(sys.argv[3]),list(range(0,192,6)))))
