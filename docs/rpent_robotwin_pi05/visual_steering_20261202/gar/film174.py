"""Capture the saved 100k predictions one command at a time, independently of teacher frames."""
from pathlib import Path
import os,sys,subprocess,json,time,hashlib,traceback
M=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(M))
G=M.parent
B=M.parents[3]
D=M/'dense158'
W=G/'handoff170'
O=M/'round174'/'films'
read=lambda p:json.loads(p.read_bytes())
kinds={370:'carry',129:'carry',199:'grasp',223:'grasp',70:'handle',234:'handle'}
seeds=tuple(kinds)
branches=(0,.5,1)
def shoot(seed,l):
    import numpy as np
    sys.path.insert(0,str(G/'native141'))
    from size_eval_episode import make_env,points,_camera_meta
    from robots.robotwin.recovery_capture import capture_before
    from size_screened_reset import setup_context
    from size_solver_cache import enable
    enable()
    assert os.environ['CUDA_VISIBLE_DEVICES']=='5'
    assert read(Path(os.environ['RLINF_OPENDW_GPU_SCOPE_MANIFEST']))['physical_gpu']==5
    book=read(B/'public/cabinet-train-origin192-v1.json')
    entry=book['by_seed'][str(seed)]
    name=f'{seed}-{kinds[seed]}'
    level=branches[l]
    ref=next(x for x in read(D/'manifest.json') if x.get('group')==name and x['branch']==level)
    t=ref['anchor'];k=ref['goals'][0]-t
    with np.load(W/'gar170-one-global_step_100000-follow.npz')as z:actions=z[f'{name}-{level}'].copy()
    with np.load(M/'follow-bank154'/(name+'.npz'))as z:prefix=z['commands_a'][:t].copy();initial=z['state'];input_rgb=z['rgb']
    gt=np.load(D/'state'/(ref['key']+'.npy'))
    col=ref['col']
    goal=gt[t+k,col:col+6]
    assert actions.shape==(50,14) and np.array_equal(initial,gt[t])
    with setup_context(book,seed,True):
        env=make_env('put_object_cabinet','demo_clean',seed,os.environ['ROBOTWIN_ASSETS_PATH'],700)
        env.reset(env_idx=[0],env_seeds=[seed])
    sub=env._sub_env(0);task=sub.task
    assert task.get_info()==entry['episode_info'] and env._episode_status(sub)['actual_seed']==seed
    env.set_task_language(entry['text'])
    cam=_camera_meta(env._get_camera(sub,'head'))
    for a in prefix:task.take_action(a.copy(),action_type='qpos')
    sys.path.append(str(B/'rlinf/docs/rpent_robotwin_pi05/visual_steering_20261202/gar'))
    from planner119 import Arm
    arm=Arm(task.robot,'right' if col else 'left')
    planned=np.stack([arm.fk(a[col:col+6])[:3] for a in actions]);dest=arm.fk(goal)[:3]
    rgb=[];tcp=[];q=[];obj=[];grip=[];wrist=[]
    for i in range(51):
        if i:task.take_action(actions[i-1].copy(),action_type='qpos')
        assert task.take_action_cnt==t+i
        st=env._robot_state(sub)
        frame=capture_before(env,sub,cam)
        rgb.append(np.stack([frame[v] for v in ('head','left_wrist','right_wrist')]))
        q.append(st['qpos_target14'].copy())
        tcp.append(np.stack([st['left_tcp_pose'],st['right_tcp_pose']]))
        obj.append(points(task).copy())
        grip.append([st['left_gripper'],st['right_gripper']])
        wrist.append([_camera_meta(env._get_camera(sub,key)) for key in ('left_wrist','right_wrist')])
    rgb=np.stack(rgb)
    assert np.array_equal(np.array(q[0],dtype=np.float32),initial)
    changes=np.any(rgb[1:,0]!=rgb[:-1,0],axis=(1,2,3))
    assert changes.sum()>30 and np.ptp(rgb,axis=(2,3,4)).min()>0
    meta=dict(stage=kinds[seed],col=col,checkpoint=100000,noise=143,seed=seed,level=level,command_start=t,slot=k,task=ref['text'],head=cam,wrist=wrist,
              frame0_equal=bool(np.array_equal(rgb[0],input_rgb)),distinct=int(changes.sum()),
              mean_difference=float(np.mean(abs(input_rgb.astype(float)-rgb[0]))))
    assert meta['frame0_equal'],meta['mean_difference']
    save=O/f'{seed}-{l}.npz'
    with open(save.with_suffix('.tmp'),'wb')as f:
        np.savez_compressed(f,plan=planned,dest=dest,rgb=rgb,tcp=np.array(tcp),q=np.array(q),world=np.array(obj),grip=np.array(grip),
                 commands=actions,prefix=prefix,target=goal,meta=json.dumps(meta,default=lambda v:np.asarray(v).tolist()))
    os.replace(save.with_suffix('.tmp'),save)
    print('OK',seed,l,meta['frame0_equal'],meta['distinct'],flush=True)
def run():
    import capture152 as src
    O.mkdir(exist_ok=True)
    env=src.environment(5)
    env.update(SIM_TWIN_TASK='put_object_cabinet',NUMBA_NUM_THREADS='1',RAYON_NUM_THREADS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    env['PYTHONPATH']+=':'+str(B/'ops')+':'+str(G/'eval143')
    assert read(Path(env['RLINF_OPENDW_GPU_SCOPE_MANIFEST']))['physical_gpu']==5

    assert env['CUDA_VISIBLE_DEVICES']=='5' and read(Path(env['RLINF_OPENDW_GPU_SCOPE_MANIFEST']))['marker_path']==env['LD_PRELOAD']
    for seed in seeds:
        for l in range(3):
            if (O/f'{seed}-{l}.npz').exists():continue
            nv=int(subprocess.check_output(['nvidia-smi','-i','5','--query-gpu=memory.free','--format=csv,noheader,nounits']))
            assert nv>=16500,nv
            print('begin',time.strftime('%T'),seed,l,nv,flush=True)
            with open(O/f'{seed}-{l}.log','ab')as h:
                subprocess.run([src.AP,'-Bu',__file__,'shoot',str(seed),str(l)],cwd=B/'rpent',env=env,stdout=h,stderr=subprocess.STDOUT,timeout=420,check=True)
            print('complete',time.strftime('%T'),seed,l,flush=True)
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='shoot':
        try:shoot(int(sys.argv[2]),int(sys.argv[3]));os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
    else:run()
