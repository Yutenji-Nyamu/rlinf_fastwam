"""H100 offline counterfactual. Only change the left jaw once release is underway."""
from pathlib import Path
import os,sys,json,numpy as np,subprocess,traceback
M=Path(__file__).resolve().parent
Z=M/'round179'
OUT=Z/'release'
H=M.parent/'handoff174/style-selection159'
def case(seed):
    return next((H/'rollouts').glob('style6-*-90000-*/formal/A/seed-'+str(seed)))
def screen():
    from equiv179 import load,drawer
    q,l,xy,o,w,mass,z=load('h100')
    valid,gap,rad,dz=drawer(q,l,o)
    grip=q[:,:,6]
    # Same jaw threshold as the task, actual TCP coordinates estimated from the planned commands.
    waiting=valid&(rad<.025)&(dz<.160)&(grip.max(1)>.55)&(grip.max(1)<=.80)
    mask=(z[:,2]=='90000')&(z[:,3]=='fast')
    records=[]
    for i in np.where(mask&waiting)[0]:
        seed=int(z[i,0]);start=int(z[i,1])
        first=int(np.flatnonzero(grip[i]>.55)[0])
        at=start+first-1+4
        root=case(seed)
        with np.load(root/'executed142.npz')as f:
            tape=f['issued14']
            if at>=len(tape) or not np.array_equal(tape[start:at],q[i,1:at-start+1]):continue
            if tape[at-4:at,6].min()<.5:continue
        records.append([seed,at])
    return records
def test(seed,at):
    from cabinet_preview75 import api
    sim=api()
    root=case(seed)
    with np.load(root/'executed142.npz')as f:
        tape=f['issued14'].astype(float);ref=f['qpos_target14'];obj=f['object_xyz']
    ep=sim['restore'](seed);task=ep.task
    err=0.
    for i,x in enumerate(tape[:at]):
        task.take_action(x.copy(),action_type='qpos')
        state=ep.env._robot_state(ep.sub)
        err=max(err,float(abs(state['qpos_target14']-ref[i]).max()),float(abs(sim['points'](task)[0]-obj[i]).max()))
    assert err<1e-5,err
    assert not task.eval_success
    n=at
    for a in tape[at:]:
        y=a.copy();y[6]=1.
        task.take_action(y,action_type='qpos')
        n+=1
        if task.eval_success:break
    success=bool(task.eval_success)
    for _ in range(200):task.scene.step()
    hold=bool(task.check_success())
    before=json.loads((root/'result.json').read_bytes())['native_success']
    report=dict(seed=seed,cut=at,steps=len(tape),prior=before,err=err,new=n,success=success,hold=hold)
    (OUT/f'{seed}.json').write_text(json.dumps(report))
if __name__=='__main__':
    if len(sys.argv)>1:
        try:
            test(*map(int,sys.argv[1:]))
            os._exit(0)
        except Exception:traceback.print_exc();os._exit(1)
    os.nice(14)
    from concurrent.futures import ThreadPoolExecutor
    import runmaterial147 as host
    assert host.env['CUDA_VISIBLE_DEVICES']=='' and host.env['VK_DRIVER_FILES']=='/dev/null'
    OUT.mkdir(exist_ok=True)
    rows=screen()
    print(rows)
    def run(one):
        seed,at=one
        with (OUT/f'{seed}.log').open('w')as f:
            return subprocess.call([host.AP,'-Bu',__file__,str(seed),str(at)],cwd=host.B/'rpent',env=host.env,stdout=f,stderr=f,timeout=130)
    assert run(rows[0])==0
    print('first ok')
    with ThreadPoolExecutor(5)as pool:
        assert sum(list(pool.map(run,rows[1:])))==0
    results=[json.loads((OUT/f'{seed}.json').read_bytes())for seed,at in rows]
    (Z/'release179.json').write_text(json.dumps(results))
    print('complete',len(results))
