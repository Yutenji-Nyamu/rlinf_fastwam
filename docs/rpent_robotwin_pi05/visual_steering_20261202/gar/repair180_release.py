"""Re-evaluate the first rejected placement correction, with and without its requested full opening."""
from pathlib import Path
import sys,os,json,subprocess
Z=Path(__file__).resolve().parent
M=Z.parent
G=M.parent
sys.path.insert(0,str(M))
read=lambda p:json.loads(p.read_bytes())

def one(r,mode):
    import numpy as np
    from cabinet_preview75 import api
    trial=r['rejections'][0]
    at=trial['step']
    seed=r['seed'];ch=r['channel']
    key=f'90000-{ch}-{seed}'
    path=next((G/'handoff174/style-selection159/rollouts').glob(f'style{ch}-*-reactive-90000-*/formal/A/seed-{seed}'))
    alt=np.load(path/f'candidate-{at:04}-0.npy').copy()
    decision=next(q for q in map(json.loads,(path/'reaction.jsonl').read_bytes().splitlines())if q['outcome']=='rejected')
    goals=decision['attempts'][1]['goals']
    slot=next(q['slot']for q in goals if q['role']=='full_open' and q['offset']==6 and q['values']==[1.0])
    with np.load(next((Z/'repairs').glob(key+'-*.npz')))as ref:
        prefix=ref['commands'][:at].copy()
        states=ref['world']
    sim=api();ep=sim['restore'](seed)
    for a in prefix:ep.task.take_action(a.copy(),action_type='qpos')
    initial=sim['points'](ep.task)
    assert np.array_equal(initial.ravel(),states[at,:6])
    q=alt.copy()
    if mode=='open':q[slot-1:,6]=1.
    for i,a in enumerate(q):
        if i==slot-1:
            delta=sim['points'](ep.task)[0]-sim['points'](ep.task)[1]
        ep.task.take_action(a.copy(),action_type='qpos')
        if ep.task.eval_success:break
    ok=bool(ep.task.eval_success)
    for _ in range(200):ep.task.scene.step()
    hold=bool(ep.task.check_success())
    row=dict(channel=ch,seed=seed,at=at,mode=mode,requested_slot=slot,
             proposed_opening=round(float(alt[slot-1,6]),5),pre_release_xy_mm=round(float(1000*np.linalg.norm(delta[:2])),2),
             pre_release_height_mm=round(float(1000*delta[2]),2),simulated=i+1,ok=ok,hold=hold)
    print(row,flush=True)
    (Z/(key+'.placed-'+mode+'.json')).write_text(json.dumps(row))
if __name__=='__main__':
    if len(sys.argv)>1:
        import traceback
        try:one(json.loads(sys.argv[1]),sys.argv[2]);os._exit(0)
        except Exception:traceback.print_exc();os._exit(1)
    import runmaterial147 as host
    assert host.env['CUDA_VISIBLE_DEVICES']=='' and host.env['VK_DRIVER_FILES']=='/dev/null'
    from concurrent.futures import ThreadPoolExecutor
    rows=[r for r in read(Z/'repair180_reasons.json')['cases']if r['rejections']and r['rejections'][0]['details'][1]['reason']=='loss_of_grip']
    assert len(rows)==8
    def go(arg):
        r,mode=arg
        key=f"90000-{r['channel']}-{r['seed']}"
        dest=Z/(key+'.placed-'+mode+'.json')
        if not dest.exists():
            with (Z/(key+'.placed-'+mode+'.log')).open('w')as f:
                subprocess.run([host.AP,'-Bu',__file__,json.dumps(r),mode],cwd=host.B/'rpent',env=host.env,stdout=f,stderr=f,check=True)
        return read(dest)
    with ThreadPoolExecutor(4)as pool:result=list(pool.map(go,[(r,mode)for r in rows for mode in ('raw','open')]))
    for a,b in zip(result[::2],result[1::2]):
        assert a['seed']==b['seed'] and a['channel']==b['channel'] and a['pre_release_xy_mm']==b['pre_release_xy_mm']
    (Z/'repair180_release.json').write_text(json.dumps(result))
    print(result)
