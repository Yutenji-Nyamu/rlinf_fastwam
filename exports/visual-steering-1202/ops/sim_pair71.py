"""Paired A-B-B-A initial observations. Never cache post-action RGB."""
from pathlib import Path
import json, hashlib, threading, time

def instrument(src):
    factory=src/'sim_bench61.py'
    baseline=factory.read_text()
    before='            screen=factory(p,seed)'
    assert baseline.count(before)==1
    factory.write_text(baseline.replace(before,'''            begin=time.monotonic()
            screen=factory(p,seed)
            (out/'screen-time.json').write_text(json.dumps({'seconds':time.monotonic()-begin}))'''))
    f=src/'sim_trial_twin.py'
    code=f.read_text()
    insert='    def replay(ep):'
    assert code.count(insert)==1
    code=code.replace(insert,'''    import sim_pair71
    paired=sim_pair71.Pair(len(seeds),folder)
    def replay(ep):''')
    target='        state()\n        frame()\n        start = time.monotonic()'
    assert code.count(target)==1
    code=code.replace(target,"        paired.check(ep)\n"+target)
    f.write_text(code)

class Pair:
    def __init__(self,count,folder):
        self.barrier=threading.Barrier(count,timeout=65)
        self.folder=folder
    def check(self,ep):
        native=None
        for i,reuse in enumerate((False,True,True,False)):
            ep.task.measure_uncached=not reuse
            self.barrier.wait()
            t=time.monotonic()
            obs,_=ep.observe()
            end=time.monotonic()
            hashes=[hashlib.sha256(obs["views"][k]["rgb"].tobytes()).hexdigest() for k in ("head","left_wrist","right_wrist")]
            if native is None:native=hashes
            assert hashes==native
            with (self.folder/f"paired-{ep.trial_lane}.jsonl").open('a')as out:
                print(json.dumps(dict(i=i,reuse=reuse,start=t,end=end,views=hashes)),file=out)
        ep.task.measure_uncached=False
        self.barrier.wait()
