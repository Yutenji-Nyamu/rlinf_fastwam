"""Recover the original failed prefixes of four independent native tasks without holding the GPUs."""
from world182 import *
from history182 import frame
sys.path[:0]=[str(M),str(M.parent/'eval174ext')]
import io,zipfile,traceback
def pull(z,key):return np.load(io.BytesIO(z.read(key+'.npy')),allow_pickle=False)
def tapes(data,t,row):
    seed=row['seed'];i=seed
    home=root(t,i)
    path=data/'natural-rollouts'/tasks[t]/f'seed-{seed}'/'policy'
    if (home/'reference.npz').exists():return
    d=read(path/'initial.json')
    assert d['episode_status']['actual_seed']==seed
    actions=np.load(path/'executed-policy-actions.npy')
    assert actions.shape==(row['n'],14)
    witness={}
    for j in (0,100,row['n']-1):
        with zipfile.ZipFile(path/'native_steps/policy'/f'step-{j:06}.npz')as z:
            assert np.array_equal(pull(z,'action14').reshape(14),actions[j])
            expected=frame(t,json.loads(pull(z,'scene_points_json').tobytes()))
            tcp=np.stack([pull(z,k+'_tcp_pose')[:3]for k in ('left','right')])
            witness[str(j)]=np.vstack([expected,tcp])
    home.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(home/'tape.npz',act=actions,**witness)
    write(home/'base.json',dict(t=t,seed=seed,episode=i,task=tasks[t],text=d['task_language'],record=row))
def check(t,i):
    base=root(t,i);meta=read(base/'base.json');r=np.load(base/'tape.npz')
    # SubEnv samples a sentence before the caller can set the recorded one.
    # Use a valid prompt schema for this bootstrap, then restore the actual instruction.
    ep=make(t,i,read(root(t,0)/'meta.json')['params'])
    try:
        q,w=world(ep);task=ep.task;meta['params']=task.get_info()
        ep.env.set_task_language(meta['text'])
        residual=0.;states=[];worlds=[];extra=[]
        for j,x in enumerate(r['act']):
            q,w=world(ep);states.append(q);worlds.append(w)
            if t==4:extra.append(task.scanner.get_functional_point(0))
            if t==3:extra.append([task.plasticbox.get_functional_point(k)[:3]for k in range(2)])
            if str(j)in r:residual=max(residual,float(np.max(abs(w-r[str(j)]))))
            task.take_action(np.array(x,dtype=float),action_type='qpos')
            if task.eval_success:break
        meta.update(steps=len(states),success=bool(task.eval_success))
        np.savez_compressed(base/'reference.npz',act=r['act'],state=states,world=worlds,extra=extra)
        write(base/'meta.json',dict(meta,error=residual))
        print('check',t,i,residual,len(states),r['act'].shape,meta['params'],r['act'].dtype,flush=True)
    finally:close(ep)
def main():
    os.nice(12)
    data=Path(sys.argv[1]);t=int(sys.argv[2]);k,n=map(int,sys.argv[3:5])
    init()
    cases=read(A/'history182.json')[t-1]['records']
    focus=['block_not_lifted','can_not_lifted','at_least_one_not_lifted','both_raised_scan_alignment'][t-1]
    rows=sorted([r for r in cases if r['outcome'] not in ('success','recovered')],key=lambda d:d['outcome']!=focus)
    rows=rows[k::n]
    for row in rows:
        tapes(data,t,row)
        if not (root(t,row['seed'])/'meta.json').exists() or not (root(t,row['seed'])/'reference.npz').exists():check(t,row['seed'])
if __name__=='__main__':
    try:main();os._exit(0)
    except Exception:traceback.print_exc();os._exit(1)
