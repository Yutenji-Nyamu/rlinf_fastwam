"""Independent replay of actual GAR commands. Default CPU checks, optional scheduled native RGB."""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import record142 as rec


def args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('case',type=Path,help='one seed directory with the original scorer and action logs')
    p.add_argument('dst',type=Path,help='new directory outside the original evaluation')
    p.add_argument('--stride',type=int,default=1)
    p.add_argument('--fps',type=int,default=25,help='playback rate, independent of simulation time')
    p.add_argument('--card',type=int,choices=(5,6),help='explicitly opt into native RGB on a free assigned card')
    p.add_argument('--verify-only',action='store_true',help='default, CPU-only state comparison')
    p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--base',type=Path,default=Path(__file__).resolve().parents[4])
    a=p.parse_args()
    a.case,a.dst,a.base=map(Path.resolve,(a.case,a.dst,a.base))
    if a.dst==a.case or a.case in a.dst.parents or min(a.stride,a.fps)<1 or (a.card and a.verify_only):
        p.error('Use a separate destination and either --verify-only or --card')
    return a


def enter(a):
    sys.path.insert(0,str(a.base/'ops'))
    from size_runtime import AP,environment
    if a.card:
        env=environment(a.card)
    else:
        env={**os.environ,**rec.load(a.base/'inference-environment.json')}
        env.update(CUDA_VISIBLE_DEVICES='',NVIDIA_VISIBLE_DEVICES='none',LD_PRELOAD='',
                   VK_ICD_FILENAMES='/dev/null',VK_DRIVER_FILES='/dev/null',
                   RPENT_LAZY_CUROBO='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                   MKL_NUM_THREADS='1',PYTHONPATH=os.pathsep.join(str(a.base/f)
                       for f in ('rpent','inference','training')))
    env['PYTHONPATH']=str(a.base/'ops')+os.pathsep+env['PYTHONPATH']
    cmd=[AP,'-Bu',str(Path(__file__).resolve()),str(a.case),str(a.dst),'--base',str(a.base),
         '--worker','--fps',str(a.fps),'--stride',str(a.stride)]
    if a.card:
        cmd+=['--card',str(a.card)]
    os.chdir(a.base/'rpent')
    os.execve(AP,cmd,env)


def native(a,init):
    from size_eval_episode import Episode,make_env,points
    from size_screened_reset import setup_context
    bank=rec.load(a.base/'public/cabinet-train-origin192-v1.json')
    seed=init['seed']
    assert os.environ['CUDA_VISIBLE_DEVICES']==str(a.card)
    assert int(rec.load(Path(os.environ['RLINF_OPENDW_GPU_SCOPE_MANIFEST']))['physical_gpu'])==a.card
    screened=(a.base/'size-ranking-1207/cabinet-screened-reset-verified.json').is_file()
    with setup_context(bank,seed,screened):
        env=make_env('put_object_cabinet','demo_clean',seed,os.environ['ROBOTWIN_ASSETS_PATH'],init['limit'])
        env.reset(env_idx=[0],env_seeds=[seed])
    sub=env._sub_env(0)
    assert env._episode_status(sub)['actual_seed']==seed
    env.set_task_language(init['goal'])
    ep=SimpleNamespace(env=env,sub=sub,task=sub.task,goal=init['goal'])
    return ep,points,lambda:Episode.observe(ep)[0]['views']


def replay(a):
    import numpy as np
    result=rec.load(a.case/'result.json')
    init,_,_,traces=rec.compact(a.case,result)
    seed=int(init['seed'])
    n=int(result['steps'])
    assert init['task']=='put_object_cabinet'
    if a.card:
        ep,points,observe=native(a,init)
    else:
        assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['VK_DRIVER_FILES']=='/dev/null'
        from cabinet_preview75 import api
        sim=api()
        ep,points=sim['restore'](seed),sim['points']
    a.dst.mkdir(parents=True,exist_ok=False)
    with np.load(a.case/'scorer.npz',allow_pickle=False)as f:
        gt=f['step_xyz_tcp_grip_qpos'][:,1:]
    paths=[rec.project(init['camera'],np.vstack([v,traces[k]])) for v,k in [
        (init['tcp']['left'],'left_tcp_xyz'),(init['tcp']['right'],'right_tcp_xyz'),
        (init['xyz'][0],'object_xyz')]]
    errors=np.zeros(28)
    frames=[]
    def iterate():
        for t in range(n+1):
            if t:
                cmd=traces['issued14'][t-1]
                ep.task.take_action(cmd,action_type='qpos')
                state=ep.env._robot_state(ep.sub)
                current=np.r_[points(ep.task).ravel(),state['left_tcp_pose'][:3],state['right_tcp_pose'][:3],
                              state['left_gripper'],state['right_gripper'],state['qpos_target14']]
                errors[:]=np.maximum(errors,np.abs(current-gt[t-1]))
                if not errors.max()<1e-5 or bool(ep.task.eval_success)!=(t==n and result['native_success']):
                    raise RuntimeError(f'State mismatch at step {t}: max abs {errors.max()}')
            if a.card and (not t%a.stride or t==n):
                views=observe()
                frames.append(t)
                yield rec.panel(views['head']['rgb'],[views[k]['rgb']for k in ('left_wrist','right_wrist')],
                    seed,n,t,t,'Replay',f'Replayed issued controls    /    RGB stride {a.stride} actions',
                    [p[max(0,t-49):t+1]for p in paths],done=result['native_success'] if t==n else None,dense=True)
    if a.card:
        rec.encode(a.dst/'dense142.mp4',iterate(),a.fps)
    else:
        for _ in iterate():
            raise RuntimeError('Unexpected CPU frame')
    receipt=dict(seed=seed,actions=n,success=result['native_success'],verified_scalars=n*len(errors),
                 max_xyz=float(errors[:6].max()),max_tcp_grip=float(errors[6:14].max()),
                 max_qpos_target=float(errors[14:].max()),frames=frames,card=a.card,policy_calls=0)
    rec.write_json(a.dst/'dense142.json',receipt)
    print('DENSE142',json.dumps(receipt),flush=True)


if __name__=='__main__':
    a=args()
    if not a.worker:
        enter(a)
    replay(a)
