"""One-step evaluation for raw or distilled drawer action experts. No default entry is changed."""
import inspect
import json
import os
from pathlib import Path
import sys
from functools import partial
from unittest.mock import patch

HERE = Path(__file__).resolve().parent


def replace(src, marker, change):
    if src.count(marker) != 1:
        raise ValueError('Check the pinned evaluation source: '+marker)
    return src.replace(marker, change)


def stage(dst):
    from sim_te109_native import stage as bare
    from size_runtime import B
    bare(dst, "control")
    path = dst/"run.py"
    ep = replace(path.read_text(), "denoising_steps=10,", "denoising_steps=1,")
    # Same observation and physics. Only the CLI memory read is replaced by the validated live query.
    query = '''            free=int(subprocess.check_output(["nvidia-smi","-i",card,"--query-gpu=memory.free",
                     "--format=csv,noheader,nounits"],text=True).strip())'''
    ep = replace(ep, query, '            from gar_memory135 import live\n            free=live(card, "free", 8000)')
    compile(ep, str(path), 'exec')
    path.write_text(ep)
    runtime = dst/"size_runtime.py"
    src = replace(runtime.read_text(), 'cmd = policy_command(args)', '''cmd = policy_command(args)
        assert Path(cmd[2]).name=="cabinet_policy73.py" and cmd[3:5]==["serve","normal"]
        cmd[2:5]=['''+repr(str(HERE/"one140.py"))+''',"serve",'''+repr(str(B/"ops"))+''']''')
    compile(src,str(runtime),'exec')
    runtime.write_text(src)


def serve():
    sys.path.insert(0, sys.argv[2])
    del sys.argv[1:3]
    import cabinet_policy73
    from size_policy_service import batched_pi05
    fixed = cabinet_policy73.policy(False)

    class One(fixed):
        def __init__(self,*args):
            super().__init__(*args)
            assert self.model.config.num_steps == 10
            object.__setattr__(self.model.config, "num_steps", 1)
            inner = self.model.predict_action_batch
            def predict(*args,**kw):
                seen=[]
                with self.model.action_in_proj.register_forward_pre_hook(
                        lambda m,x: seen.append(tuple(x[0].shape[:2]))):
                    value=inner(*args,**kw)
                if seen != [(16,50)]:
                    raise ValueError(f"Wrong number or shape of model calls: {seen}")
                return value
            self.model.predict_action_batch = predict
            print("M1 guard active, H50 B16",flush=True)

    batched_pi05.BatchedPi05=One
    batched_pi05.main()


def evaluate(root, ckpt, dry=False):
    import gar_eval117 as a
    from gar_memory135 import live
    q=a.q
    root.mkdir(exist_ok=True)
    assert not q.read(ckpt/"size_policy.json")["gar_guided"]
    dst=root/"entry"
    dst.mkdir(exist_ok=True)
    stage(dst)
    audit = replace(inspect.getsource(a.audit),'(50, 10, 700)','(50, 1, 700)')
    namespace = dict(vars(a))
    exec(compile(audit, 'audit140', 'exec'),namespace)
    spec=a.candidate(ckpt,root,'ae')
    assert len(q.cohort('formal',spec['label'])[1]['seeds'])==192
    if dry:
        print('validated M1 evaluation, step',spec['step'])
        return
    # A dedicated directory protects both M10 and any completed M1 evaluations.
    q.save(root/'capacity-A.json',dict(chosen=48))
    wave = partial(q.wave, memory_used=partial(live,field="used"))
    with patch.object(q,"OPS",dst), patch.object(q,"wave",wave), patch.object(a,'audit',namespace['audit']):
        best=a.select(root/'selection',[ckpt])
    print("M1 verified",best['success'],best['n'],best["calls"],flush=True)


if __name__=="__main__":
    if sys.argv[1]=="serve":
        serve()
    elif sys.argv[1] in ("evaluate","check"):
        evaluate(Path(sys.argv[2]),Path(sys.argv[3]),sys.argv[1]=="check")
    else:
        raise ValueError(sys.argv[1])
