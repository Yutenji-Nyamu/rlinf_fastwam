"""CPU-only check of the native switch, per-layout controls and crossover accounting."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
if not (here/"pose_switch.py").exists():
    sys.path.insert(0,str(here.parent/"pose-sync"))
from closed_native import install
from closed_job import summarize


def check_switch(arm):
    class Context:
        def __init__(self):
            self.flags=(True,False,False)
        def get_physx_update_transformations_settings(self):
            return self.flags
        def set_physx_update_transformations_settings(self, update_to_usd):
            self.flags=(update_to_usd,False,False)
    class Loop:
        def reset(self, req):
            return {"audit":{"layout_ids":req["layout_ids"],"layouts":[self.pools[req["mode"]][i]["digest"] for i in req["layout_ids"]]}}
        def step(self, req):
            self.env.take_action_batch()
            return 1
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        sim=SimpleNamespace(step=lambda: None)
        env=SimpleNamespace(sim=SimpleNamespace(sim=sim),physics_context=Context(),take_action_batch=lambda:[sim.step() for _ in range(10)])
        loop=Loop()
        loop.env=env
        loop.output=Path(tmp)
        loop.cfg={"pose_policy_arm":arm}
        loop.train_renderer="chunk"
        loop.pools={"eval":[{"digest":i} for i in range(32)],"train":[]}
        loop.invalid_layouts={"eval":set(),"train":set()}
        install(SimpleNamespace(NativeLoop=Loop))
        r=loop.reset(dict(mode="train",layout_ids=list(range(16)),group_size=1))
        assert r["audit"]["layouts"]==list(range(16))
        loop.step(dict(mode="train"))
        report=json.loads((loop.output/"writeback.json").read_text())
        assert report["physics_steps"]==10 and report["pose_writes"]==(1 if arm=="end" else 10)


def main():
    rows={}
    for gpu in (5,6):
        lanes=list(range(16*(gpu-5),16*(gpu-4)))
        rows[gpu]={arm:dict(layouts=lanes,digests=lanes,prompts=["a"]*16,requested=lanes,
            gpu=gpu,frozen_model="frozen",noise_seed_scheme="by layout",act_s=1,reset_s=2,wall_s=3,
            physics={},rows=[dict(layout=i,actions=700,success=i%2==0,bottles=3) for i in lanes]) for arm in ("base","repeat","end")}
    assert summarize(rows)["arms"]["end"]["success"]==16
    for arm in ("base","repeat","end"):
        check_switch(arm)
    for name in ("closed_policy.py","closed_job.py","closed_native.py"):
        compile((here/name).read_text(encoding="utf-8"),name,"exec")
    print("Passed crossover, 32 distinct layouts and native 10-step writeback controls.")


if __name__=="__main__":
    main()
