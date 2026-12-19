"""Measure contact and actual drawer travel with identical right-side commands."""
import inspect
import json
from pathlib import Path
import sys, os
import chain109
from carry114 import run


def instrument():
    src=inspect.getsource(chain109.episode)
    a="before=64 if legacy else 88 if variant in ('lift','settle') else 0"
    b="for r in right:"
    c="        opened=bool("
    assert all(src.count(p)==1 for p in (a,b,c))
    src=src.replace(a, "before=64 if delay else 88")
    src=src.replace(b,"""for _ in range(max(0,delay-1)):
            task.take_action(cmd.copy(), action_type='qpos')
        log=[]
        for j,r in enumerate(right,1):""")
    src=src[:src.index(c)]+"""
            if j in (52,65,81,88,103,120,131,139):
                travel=(xyz0[1,1]-api["points"](task)[1,1])*1000
                log.append([j,int(bits()[1,1]),round(float(travel),2),round(float(state()['right_gripper']),3),
                            np.round(np.array(state()['right_tcp_pose'][:3])*1000,2).tolist()])
        return dict(seed=seed, wait=None if delay==0 else delay-1, log=log)
"""
    exec(compile(src,"probe_order","exec"),vars(chain109))


if __name__=='__main__':
    z,part,count,*seeds=sys.argv[1:]
    bank=json.loads((Path(z).parents[1]/'public/cabinet-train-origin192-v1.json').read_bytes())
    indices=[sorted(bank['seeds']).index(int(i)) for i in seeds]
    instrument()
    ref=json.load(sys.stdin)
    original=chain109.episode
    def compare(*args):
        out=[]
        for delay in (0,1,25):
            chain109.delay=delay
            out.append(original(*args))
        return dict(seed=args[1],modes=out)
    chain109.episode=compare
    run(Path(z),ref,int(part),int(count),indices,3,[2])
    os._exit(0)
