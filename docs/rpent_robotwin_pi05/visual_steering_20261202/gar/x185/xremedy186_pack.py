"""Rebuild exact mixed controls first. Separate control qualification from three-camera capture."""
from pathlib import Path
import os, sys, time, json, hashlib, traceback, subprocess, contextlib, ast
import semantic186 as sem
X=Path(__file__).resolve().parent
M=X.parent
G=M.parent
B=G.parents[2]
sys.path[:0]=list(map(str,(X,M/'recovery185',M/'five182',M/'baseline183',M/'multi181',M,G/'eval182ext',G/'native141',B/'ops')))
OUT=sem.H/'xremedy186'
DEST=sem.H/'xremedy186_pack'
CASES=[(1,24,'retarget/27'),(2,41,'followup/2-41-0'),(0,1957,'restage/0-1957')]
key=lambda t,s:f'xrecover186-{t}-{s}'
read=sem.read
save=sem.save
def load(path):
    with np.load(path,allow_pickle=False)as z:return dict(z)
def replay(t,s,row,ee,act,paths,shoot=None,validate=None,strict=True):
    taskname=sim.tasks[t]
    os.environ['SIM_TWIN_TASK']=taskname
    ep=sim.make(t,s,row['episode_info'])
    task=ep.task;task.actor_pose=True
    try:
        assert task.get_info()==row['episode_info'] and ep.env._episode_status(ep.sub)['actual_seed']==s
        ep.env.set_task_language(row['text'])
        def bind(side):
            def consume(goal):
                k=side[0]+str(task.take_action_cnt)+'_'
                assert np.array_equal(goal,paths[k+'request'])
                d=dict(status=paths[k+'status'].item())
                if d['status']=='Success':
                    d.update(position=paths[k+'position'].copy(),velocity=paths[k+'velocity'].copy())
                return d
            setattr(task.robot,side+'_plan_path',consume)
        bind('left');bind('right')
        n=len(ee)+len(act)
        if shoot:shoot.begin(task)
        frames=[];err=0.
        for j in range(n+1):
            q,y=sim.measure(ep)
            state=sim.state(ep)
            robot=np.concatenate([state[k] for k in ('arm_qpos_real12','left_tcp_pose','right_tcp_pose')])
            frames.append((q,robot,y))
            if validate is not None:
                err=max(err,float(np.max(abs(q-validate['q'][j]))),float(np.max(abs(y-validate['w'][j]))))
                if 'robot'in validate:err=max(err,float(np.max(abs(robot-validate['robot'][j]))))
                assert err<1e-5,(j,err)
            if j==n or (not strict and task.eval_success):break
            assert not task.eval_success
            if shoot:shoot.take(task,j)
            with patch.object(task,'_update_render',lambda:None):
                if j<len(ee):task.take_action(ee[j].astype(float),action_type='ee')
                else:task.take_action(act[j-len(ee)].astype(float),action_type='qpos')
        ok=bool(task.eval_success)
        if strict:assert ok and task.take_action_cnt==n
        for _ in range(200):task.scene.step()
        stable=bool(task.check_success())
        after=sim.measure(ep)[1]
        if strict:assert stable
        if validate is not None:
            err=max(err,float(np.max(abs(after-validate['after']))))
            assert err<1e-5
        q,robot,y=map(np.stack,zip(*frames))
        return dict(q=q,robot=robot,w=y,after=after),dict(n=len(q)-1,ok=ok,stable=stable,error=err)
    finally:sim.close(ep)
def init(render=False):
    global np,sim,patch
    import numpy as np
    from unittest.mock import patch
    import rebuild as sim
    sem.np=np;sem.sim=sim
    if not render:
        from sim_cpu79 import prepare_physics
        assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['VK_DRIVER_FILES']=='/dev/null'
        prepare_physics();sim.init()
def build(i):
    import xdata as xd
    from xpolicy import decode
    import arm183
    from scipy.spatial.transform import Rotation
    # Use only the shipping, pure NumPy encode function. The CPU simulator needs no Torch initialization.
    source=X/'xmodel.py'
    fn=next(node for node in ast.parse(source.read_text()).body if isinstance(node,ast.FunctionDef) and node.name=='encode')
    env=dict(np=np,Rotation=Rotation)
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(source),'exec'),env)
    encode=env['encode']
    t,s,group=CASES[i]
    d=DEST/'control'/key(t,s)
    if (d/'ready.json').exists():return
    d.mkdir(exist_ok=True,parents=True)
    src=sem.H/'native186/scores'/str(t)/'5'/str(s)
    meta=read(src/'result.json')
    bank=sim.bank(t);row=bank['by_seed'][str(s)]
    assert meta['scenes']==bank['sha256'] and meta['text']==row['text'] and meta['task']==sim.tasks[t]
    assert meta['seed']==s and not meta['success'] and meta['space']=='ee'
    old=load(src/'tape.npz')
    for k,x in old.items():assert sim.digest(x)==meta['hashes'][k]
    receipt=read(OUT/(group+'.json'))
    info=(receipt if isinstance(receipt,list) else receipt['trials'])[-1]
    assert info['verified'] and info['ok'] and info['stable']
    tr=load(OUT/(group+'.npz'));ee=tr['ee'];act=tr['act']
    cut=len(ee);n=cut+len(act)
    assert info['prefix']==sim.digest(ee) and info['suffix']==sim.digest(act)
    assert np.array_equal(ee,old['commands'][:cut]) and info['cut']==cut
    path=load(OUT/'native'/f'{t}-{s}.npz')
    paths={k:v for k,v in path.items()if k[0]in 'lr' and k[1:k.index('_')].isdigit() and int(k[1:k.index('_')])<=cut}
    assert sum(k.endswith('_request')for k in paths)==cut*2
    np.savez_compressed(d/'plans.npz',**paths)
    ref=dict(w=tr['w'],after=tr['after'],q=tr['q'] if 'q'in tr else tr['states'][:,:14])
    data,r=replay(t,s,row,ee,act,paths,validate=ref)
    q,robot,y=[data[k]for k in ('q','robot','w')]
    err=max(float(np.max(abs(a[:cut+1]-b[:cut+1]))) for a,b in (
        (q,old['states'][:,:14]),(robot,old['states'][:,14:]),(y[:,:-2],old['world'])))
    assert err<1e-5
    ix=np.asarray([x['start'] for x in meta['calls']]+[meta['steps']])
    assert len(ix)==len(old['images']) and ix[0]==0
    idx=ix<=cut
    np.savez_compressed(d/'observations.npz',steps=ix[idx],**{k:old[k][idx] for k in ('images','intrinsic','extrinsic')})
    poses=xd.FK().ee(q)
    code=encode(poses)
    decoded=decode(code[cut+1:])
    a=poses[cut+1:].reshape(-1,8);b=decoded.reshape(-1,8)
    p_err=float(np.max(abs(a[:,:3]-b[:,:3])))
    q_err=float(np.max(1.-abs((a[:,3:7]*b[:,3:7]).sum(1))))
    assert p_err<1e-5 and q_err<1e-5
    starts=np.arange(cut,n)
    valid=np.minimum(160,n-starts)
    np.savez_compressed(d/'execution.npz',**data,ee=ee,act=act)
    np.save(d/'q.npy',q)
    np.savez_compressed(d/'xlabels.npz',steps=starts,valid=valid,proprio20=code[cut:-1],action20=code[cut+1:],
                         ee16=poses[cut+1:],decoded16=decoded)
    # Independent CPU direct-IK diagnostic of the actual X->RT2 thresholded commands.
    arms=arm183.load(xd.KIN)
    projected,ik=arm183.project(arms,q[cut].astype(float),decoded.reshape(-1,2,8),pad=0.)
    v,check=replay(t,s,row,ee,projected,paths,strict=False)
    assert np.array_equal(v['q'][:cut+1],q[:cut+1]) and np.array_equal(v['w'][:cut+1],y[:cut+1])
    check.update(position_max_mm=float(np.max(ik[:,:,0])*1000),rotation_max_rad=float(np.max(ik[:,:,1])),
                 gripper_changed=int(np.count_nonzero(abs(a[:,7]-np.clip(b[:,7],0.,1.))>.01)))
    np.savez_compressed(d/'numerical.npz',**v,act=projected,ik=ik)
    stats=dict(key=key(t,s),branch=group,t=t,seed=s,task=sim.tasks[t],text=row['text'],params=row['episode_info'],
          success=r['ok'],stable=r['stable'],cut=cut,n=n,stop=n,starts=starts.tolist(),
          events=sim.events(q,t),style='recovery',info_ok=True,source='mixed',prefix=info['prefix'],
          suffix=info['suffix'],original_error=err,drift=r['error'],sparse_steps=ix[idx].tolist(),
          position_err=p_err,quat_err=q_err,projected=check,
          files={p.name:xd.digest(p)for p in sorted(d.glob('*.np*'))})
    save(d/'ready.json',stats)
    print(stats['key'],n,cut,r,check,file=sys.__stdout__,flush=True)
def run():
    from cpu import AP,B,cfg
    env=dict(cfg,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
    assert env['CUDA_VISIBLE_DEVICES']=='' and env['VK_DRIVER_FILES']=='/dev/null'
    DEST.mkdir(exist_ok=True)
    ps=[subprocess.Popen([AP,'-Bu',str(Path(__file__).resolve()),str(i)],cwd=B/'rpent',env=env) for i in range(3)]
    assert [p.wait()for p in ps]==[0,0,0]
    items=[read(DEST/'control'/key(t,s)/'ready.json')for t,s,_ in CASES]
    cnt=sum(len(x['starts'])for x in items)
    assert cnt==749
    save(DEST/'control.json',dict(items=items,starts=cnt,admitted=False))
if __name__=='__main__':
    if len(sys.argv)==1:run()
    else:
        try:
            os.nice(12)
            with open(os.devnull,'w')as log,contextlib.redirect_stdout(log):init();build(int(sys.argv[1]))
            os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
