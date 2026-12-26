"""Standalone physical test from the saved time-200 scene. Stop at first success or 100 commands."""
from release179 import M,case
from pathlib import Path
import os,json,sys,subprocess,traceback,numpy as np
from concurrent.futures import ThreadPoolExecutor
P=M/'round180'/sys.argv[1]
def test(seed,tag):
    from cabinet_preview75 import api
    sim=api()
    root=case(seed)
    with np.load(root/'executed142.npz')as f:
        tape=f['issued14'].astype(float);ref=f['qpos_target14'];obj=f['object_xyz']
    with np.load(P/f'pred-{seed}.npz')as a:plan=a[tag].astype(float)
    ep=sim['restore'](seed);task=ep.task
    err=0.
    for i,x in enumerate(tape[:200]):
        task.take_action(x.copy(),action_type='qpos')
        state=ep.env._robot_state(ep.sub)
        err=max(err,float(abs(state['qpos_target14']-ref[i]).max()),float(abs(sim['points'](task)[0]-obj[i]).max()))
    assert err<1.e-5 and not task.eval_success
    n=200
    for a in plan:
        task.take_action(a.copy(),action_type='qpos')
        n+=1
        if task.eval_success:break
    success=bool(task.eval_success)
    for _ in range(200):task.scene.step()
    hold=bool(task.check_success())
    (P/'tests'/f'{tag}-{seed}.json').write_text(json.dumps(dict(seed=seed,tag=tag,err=err,n=n,ok=success,hold=hold)))
if __name__=='__main__':
    if len(sys.argv)>2:
        try:
            test(int(sys.argv[2]),sys.argv[3]);os._exit(0)
        except Exception:traceback.print_exc();os._exit(1)
    os.nice(14)
    import runmaterial147 as host
    assert not host.env['CUDA_VISIBLE_DEVICES'] and host.env['VK_DRIVER_FILES']=='/dev/null'
    dest=P/'tests';dest.mkdir(exist_ok=True)
    jobs=[(r['seed'],tag)for r in json.loads((P/'guidance180.json').read_bytes()) for tag in ('baseline','guided')]
    def one(pair):
        seed,tag=pair
        with (dest/f'{tag}-{seed}.log').open('w')as f:
            return subprocess.call([host.AP,'-Bu',__file__,sys.argv[1],str(seed),tag],env=host.env,cwd=host.B/'rpent',timeout=165,stdout=f,stderr=f)
    with ThreadPoolExecutor(7)as pool:
        assert sum(list(pool.map(one,jobs)))==0
    rows=[json.loads((dest/f'{tag}-{seed}.json').read_bytes())for seed,tag in jobs]
    (P/'pair180.json').write_text(json.dumps(rows))
    print(len(rows),sum(r['ok']and r['hold'] for r in rows))
