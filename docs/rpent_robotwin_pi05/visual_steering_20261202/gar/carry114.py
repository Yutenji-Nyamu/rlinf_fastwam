"""Count issued semantic goals. Never use eventual success or the seed for control."""
import json, os, sys
from pathlib import Path
import numpy as np
import chain109
from chain110 import Carry, grasp_pose
from prefix114 import install


class Semantic(Carry):
    cap = 4
    omit = None

    def step(self, obs):
        prev, opened = self.knots, self.open
        self.check(obs)
        if not self.i or prev is not self.knots or opened != self.open:
            if self.open is not None:
                self.events.append([self.i, 'release', [1]])
            else:
                names = {1: ['lower'], 3: ['clear', 'over', 'lower'],
                         4: ['retreat', 'cross', 'over', 'lower']}
                labels = ['unload'] if self.reason == 'relax' else names[len(self.knots)-1]
                # Keep the full proposal for the same feedback checks. Interpolate
                # using only the selected targets, starting at the measured position.
                selected = list(zip(labels, self.knots[1:]))
                if self.reason == 'side' and self.omit:
                    selected = [(name,p) for name,p in selected if name != self.omit]
                if self.cap == 2 and os.getenv("KEEP_CLEAR") and len(selected) > 2:
                    selected = [selected[0], selected[-1]]
                selected = selected[-self.cap:]
                self.selected = [self.knots[0]] + [p for name,p in selected]
                self.events.append([self.i, '+'.join(name for name,p in selected),
                                    [int(t-self.i) for name,(t,q) in selected]])
        full = self.knots
        self.knots = self.selected if self.open is None else full
        self.q = self.draft(1)[0]
        self.knots = full
        self.i += 1
        return self.q.copy()


def run(z, ref, part, count, indices, k, caps):
    path=z.parents[1]/"ops/cabinet_cpu_replay.py"
    api=dict(__name__="__main__",__file__=str(path))
    exec(compile(path.read_text().split('if __name__=="__main__":')[0],str(path),"exec"),api)
    api["enable"]()
    install(chain109,k=k)
    bank=json.loads((z.parents[1]/"public/cabinet-train-origin192-v1.json").read_bytes())
    calibration=json.loads((Path(chain109.__file__).parent/'vision107.json').read_bytes())['calibration']
    dest=api['EVALUATION']/'cabinet-placement75-early-36000-cabinet-train-origin192-v1/formal/A'
    samples=list(chain109.inputs(dest))
    finder=chain109.ObjectRGB.fit([h for _,h,_,_ in samples[:32]])
    for cap in caps:
        for j in indices[part::count]:
            seed,image,camera,_=samples[j]
            pose=grasp_pose(image,camera,finder)
            Semantic.cap=cap
            Semantic.events=[]
            row=chain109.episode(api,seed,pose,ref,bank['by_seed']['0']['initial_xyz'][1][0],
                                dest/f'seed-{seed}',calibration,'lift',Semantic)
            row.update(cap=cap,k=k,events=Semantic.events)
            if Semantic.omit:
                row['omit'] = Semantic.omit
            print('ROW114='+json.dumps(row),flush=True)


if __name__ == '__main__':
    z,part,count,stride,k,*caps=sys.argv[1:]
    Semantic.omit=os.getenv('OMIT_DETOUR') or None
    if Semantic.omit not in (None, 'retreat', 'cross', 'over'):
        raise ValueError(Semantic.omit)
    run(Path(z),json.load(sys.stdin),int(part),int(count),list(range(0,192,int(stride))),
        (k if k=="derived" else int(k)),list(map(int,caps)))
    sys.stdout.flush()
    os._exit(0)
