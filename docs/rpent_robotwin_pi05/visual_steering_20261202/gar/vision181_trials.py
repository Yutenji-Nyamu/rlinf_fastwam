"""Evaluate vision181 on physical execution. Resolution is one regenerated chunk:
success scores stop there, unresolved cases need fresh observations, never a spliced suffix.
Only execution and metrics use simulation. No state from it feeds the controller.
"""
from vision181 import read,rootof,triggered,key,HERE,M,inputs
import sys,os,json,time,subprocess,numpy as np,traceback
from concurrent.futures import ThreadPoolExecutor
folder=HERE/'trials'
def trial(d,mode):
    from cabinet_preview75 import api
    sim=api()
    seed=d['seed'];t=d['seen'][-1]['start']
    root=rootof(d)
    with np.load(root/'executed142.npz')as a:
        tape=a['issued14'].astype(float)[:t]
        xyz=a['object_xyz'][:t];tcp=a['left_tcp_xyz'][:t]
    plan=inputs(root,t)[3].astype(float)
    slot=d['seen'][-1]['rule']['action']
    if mode=='direct_open':plan[slot:,6]=1.0
    elif mode=='guided':
        with np.load(HERE/'models'/('pred-'+key(d)+'.npz'))as a:
            assert np.max(np.abs(a['baseline']-plan))<1e-5
            plan=a['guided'].astype(float)
    else:assert mode=='original'
    ep=sim['restore'](seed);task=ep.task
    err=0.
    for idx,x in enumerate(tape):
        task.take_action(x.copy(),action_type='qpos')
        err=max(err,float(np.max(abs(sim['points'](task)[0]-xyz[idx]))),
                float(np.max(abs(np.asarray(task.robot.get_left_tcp_pose())[:3]-tcp[idx]))))
    assert err<1e-5 and not task.eval_success,err
    for j,x in enumerate(plan):
        task.take_action(x.copy(),action_type='qpos')
        if task.eval_success:break
    ok=bool(task.eval_success)
    for _ in range(200):task.scene.step()
    result=dict(style=d['style'],seed=seed,t=t,err=err,mode=mode,steps=t+j+1,
                success=ok,stable=bool(task.check_success()),slot=int(slot)+1)
    out=folder/(key(d)+'-'+mode+'.json')
    out.write_text(json.dumps(result))
def main():
    os.nice(14)
    import runmaterial147 as host
    assert not host.env['CUDA_VISIBLE_DEVICES'] and host.env['VK_DRIVER_FILES']=='/dev/null'
    folder.mkdir(exist_ok=True)
    tests=[x for x in read(HERE/'scan.json')if triggered(x)]
    def run(pair):
        x,mode=pair
        name=key(x)+'-'+mode
        if (folder/(name+'.json')).is_file():return 0
        with (folder/(name+'.log')).open('w')as log:
            rc=subprocess.call([host.AP,'-Bu',__file__,json.dumps(x),mode],cwd=host.B/'rpent',
                           env=host.env,stdout=log,stderr=log,timeout=240)
        print(time.strftime('%H:%M:%S'),name,rc,flush=True)
        return rc
    jobs=[(x,mode) for mode in sys.argv[1:]for x in tests]
    with ThreadPoolExecutor(14)as pool:res=list(pool.map(run,jobs))
    assert not any(res)
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1].startswith('{'):
        try:trial(json.loads(sys.argv[1]),sys.argv[2]);os._exit(0)
        except Exception:traceback.print_exc();os._exit(1)
    main()
