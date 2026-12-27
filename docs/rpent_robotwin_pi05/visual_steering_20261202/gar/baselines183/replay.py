"""Evaluate adapted reference actions under native physics. No learned policy here."""
from rtcase import *
from world182 import init
def run(f):
    b=bank();seed=int(f.name.split('_')[0])
    ep=cpu_scene(b,seed)
    task=ep.task
    try:
        a=np.load(f)['positions']
        step=0;trace=[]
        for u in a:
            task.take_action(u.astype(float),'qpos')
            trace.append(report(task,ep));step+=1
            if task.eval_success:break
        success=bool(task.eval_success)
        for _ in range(200):task.scene.step()
        result=dict(task=TASK,diagnostic=f.stem,seed=seed,steps=step,success=success,stable=bool(task.check_success()))
        np.save(f.with_suffix('.trace.npy'),np.stack(trace))
        f.with_suffix('.json').write_text(json.dumps(result))
        print(result)
    finally:released(ep)
if __name__=='__main__':
    try:
        init()
        for path in sys.argv[1:]:
            f=Path(path)
            if not f.with_suffix('.json').exists():run(f)
        sys.stdout.flush();os._exit(0)
    except BaseException:traceback.print_exc();sys.stderr.flush();os._exit(1)
