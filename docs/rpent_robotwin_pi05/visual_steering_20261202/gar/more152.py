"""At the first rejected choice, diagnose reachability with the existing privileged teacher.
The selector only sees the committed decision. Success flags are read after the intervention.
"""
from pathlib import Path
import contextlib,json,numpy as np,sys,io,os,gc
H=Path(__file__).resolve().parent
def first_ticket(stream):
    for event in stream:
        if event['outcome']!='rejected':continue
        d=event['decision']
        assert d['cut']==event['start']
        return {k:d[k] for k in ('route','cut','first','reason','axis','tilt') if k in d}
def run(sim,folder,d):
    from planner119 import Arm
    from route141_replay import recover
    cal=json.loads((H.parent/'eval143/calibration119.json').read_bytes())
    seed=int(folder.name.split('-')[-1])
    with np.load(folder/'executed142.npz')as z:
        past=z['issued14'][:d['cut']];obj=z['object_xyz'][:len(past)]
        cmd=z['issued14'][len(past):len(past)+50]
    base=np.load(folder/f"proposal-{len(past):04d}.npy")
    assert np.array_equal(cmd,base)
    ep=sim['restore'](seed);task=ep.task;arm=Arm(task.robot,'left')
    origin=sim['points'](task).copy()
    states=[]
    for a in past:
        task.take_action(a.copy(),action_type='qpos')
        states.append(sim['points'](task)[0].copy())
    err=float(np.max(np.abs(obj-np.array(states)))*1000)
    assert err<.01 and not task.eval_success
    tape=[]
    step=task.take_action
    def take(a,*args,**kwargs):
        tape.append(np.array(a).copy())
        return step(a,*args,**kwargs)
    task.take_action=take
    try:r=recover(ep,sim,arm,origin,d,cal,base,d.get('axis','x'),d.get('tilt',False))
    except ValueError as e:r={'stop':str(e)}
    task.take_action=step
    end=task.take_action_cnt
    assert len(tape)==end-len(past)
    (H/'more152').mkdir(exist_ok=True)
    np.savez_compressed(H/f'more152/{seed}.npz',past=past,tape=np.array(tape))

    success=bool(task.eval_success)
    for _ in range(200):task.scene.step()
    return dict(seed=seed,ticket=d,max_error_mm=err,steps=int(end),success=success,
        stable=bool(task.check_success()),before=bool(json.loads((folder/'result.json').read_bytes())['native_success']),
        trace={k:v for k,v in r.items() if k in ('bits','rise_mm','stop','stages','drawer_mm')})
if __name__=='__main__':
    from cabinet_preview75 import api
    sim=api()
    root,=(H.parent/'one-selection149front').glob('rollouts/*/formal/A')
    out=[]
    for f in sorted(root.glob('seed-*/reaction.jsonl'))[int(sys.argv[2])::int(sys.argv[3])]:
        d=first_ticket(map(json.loads,f.read_text().splitlines()))
        if d is None:continue
        with contextlib.redirect_stdout(io.StringIO()):r=run(sim,f.parent,d)
        print(r,flush=True);out.append(r)
        gc.collect()
    (H/f'more152-{sys.argv[2]}.json').write_text(json.dumps(out,default=lambda x:x.item()))
    os._exit(0)
