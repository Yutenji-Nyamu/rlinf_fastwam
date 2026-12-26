"""Offline paired motion probe. Test the entire regenerated proposal from the same state and split at the original requested opening index."""
from watch180_replay import M,H,HERE,read,key,rows
from pathlib import Path
import json,os,sys,traceback,subprocess,numpy as np
from concurrent.futures import ThreadPoolExecutor
folder=HERE/'one180'
def trial(d,mode):
    from cabinet_preview75 import api
    sim=api()
    seed=d['seed'];t=d['t']
    root=H/'rollouts'/d['label']/'formal/A'/('seed-'+str(seed))
    with np.load(root/'executed142.npz')as a:
        tape=a['issued14'].astype(float)[:t]
        xyz=a['object_xyz'][:t];tcp=a['left_tcp_xyz'][:t]
    f=root/f'proposal-{t:04d}.npy'
    with np.load(root/f'input-{t:04d}.npz')as a:plan=(np.load(f) if f.exists() else a['actions']).astype(float)
    horizon=int(np.flatnonzero(plan[:,6]>.2)[0])
    assert horizon>0
    segment=plan[:horizon]
    output=M/'round180/reask'
    with np.load(output/('pred-'+d['style']+'-'+str(seed)+'.npz'))as data:
        assert np.max(abs(data['baseline']-plan))<1e-5
        plan=data['guided'].astype(float)
    segment=plan[:horizon]
    ep=sim['restore'](seed);task=ep.task
    seq=[]
    for x in np.concatenate([tape,segment]):
        task.take_action(x.copy(),action_type='qpos')
        seq.append(np.stack([sim['points'](task)[0].copy(),np.asarray(task.robot.get_left_tcp_pose())[:3]]))
    seq=np.array(seq)
    err=float(np.max(abs(seq[:t,0]-xyz)))
    te=float(np.max(abs(seq[:t,1]-tcp)))
    assert max(te,err)<1e-5,(te,err)
    rel=seq[t-1:,0]-seq[t-1:,1]
    drift=np.linalg.norm(rel-rel[0],axis=1)*1000
    added=(seq[t-1:,1,2]-seq[t-1:,0,2]+rel[0,2])*1000
    r=dict(seed=seed,style=d['style'],reason=d['reason'],mode=mode,horizon=horizon,t=t,steps=len(segment),
           err=err,tcp_err=te,offset=float(drift.max()),descent=float(added.max()),
           sep_mm=float(np.max(np.linalg.norm(rel,axis=1)*1000)),first_cm=next((i for i,x in enumerate(drift)if x>10),None))
    if mode=='guided':
        for x in plan[horizon:]:
            task.take_action(x.copy(),action_type='qpos')
            if task.eval_success:break
        r['success']=bool(task.eval_success)
        for _ in range(200):task.scene.step()
        r['stable']=bool(task.check_success())
    (folder/(key(d)+mode+'.json')).write_text(json.dumps(r))
def main():
    os.nice(12)
    sys.path.insert(0,str(M))
    import runmaterial147 as host
    assert not host.env['CUDA_VISIBLE_DEVICES'] and host.env['VK_DRIVER_FILES']=='/dev/null'
    import time
    for _ in range(100):
        if (M/'round180/reask/guidance180.json').exists():break
        time.sleep(2)
    assert len(read(M/'round180/reask/guidance180.json'))==17
    folder.mkdir(exist_ok=True)
    tests=[x for x in json.loads((M/'round180/track180.json').read_bytes())if x['rescued']]
    selected=[r for r in rows() if r['model']==90000 and any((r['seed'],r['style'],r['t'])==(v['seed'],v['style'],v['t'])for v in tests)]
    assert len(selected)==17
    jobs=[(x,mode) for x in selected for mode in ('guided',)]
    def run(pair):
        x,mode=pair
        with (folder/(key(x)+mode+'.log')).open('w')as log:
            rc=subprocess.call([host.AP,'-Bu',__file__,json.dumps(x),mode],cwd=host.B/'rpent',env=host.env,stdout=log,stderr=log,timeout=175)
        print(key(x),mode,rc,flush=True)
        return rc
    with ThreadPoolExecutor(17)as pool:res=list(pool.map(run,jobs))
    assert not any(res)
    (folder/'results.json').write_text(json.dumps([read(folder/(key(x)+mode+'.json'))for x,mode in jobs]))
if __name__=='__main__':
    if len(sys.argv)>1:
        try:trial(json.loads(sys.argv[1]),sys.argv[2]);os._exit(0)
        except Exception:traceback.print_exc();os._exit(1)
    main()
