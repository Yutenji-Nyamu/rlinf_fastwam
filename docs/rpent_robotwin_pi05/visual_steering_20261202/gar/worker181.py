"""RoboTwin 50-task baseline. One deterministic seed per claim, no cross-task control."""
import os,sys,time,json,hashlib,traceback,importlib,gc
from pathlib import Path
from unittest.mock import patch
import numpy as np
_renderer=[]
from size_official_cohort import native_configuration,read,save,digest,UPSTREAM,valid_training_language
D=Path(__file__).resolve().parent
from screen181 import snap
def reset_env(bank,seed,row):
    from robots.robotwin.env_server import make_env
    from robotwin.envs import vector_env as vector
    name=bank['task']
    limit=int(vector.load_task_config('_eval_step_limit')[name])
    def setup(s):
        assert s.task_name==name and s.env_seed==seed
        s.close()
        s.task=vector.class_decorator(name)
        s.episode_info_list=[dict(row['episode_info'])]
    assert all(row['expert'].values())
    assert hashlib.sha256(Path(vector.__file__).read_bytes()).hexdigest()==bank['runtime_sources']['vector_env']
    with patch.object(vector.SubEnv,'setup_task',setup):
        env=make_env(name,'demo_clean',seed,os.environ['ROBOTWIN_ASSETS_PATH'],limit)
        env.reset(env_idx=[0],env_seeds=[seed])
    sub=env._sub_env(0)
    task=sub.task
    # Keep the Vulkan renderer alive across resets. Each episode owns fresh
    # physics, objects, cameras and frames, even if the assets match.
    if not _renderer:_renderer.append(task.renderer)
    assert env._episode_status(sub)['actual_seed']==seed
    env.set_task_language(row['text'])
    if name=='put_object_cabinet':
        xy=[task.object.get_pose().p,task.cabinet.get_functional_point(0)[:3]]
        assert np.allclose(xy,row['initial_xyz'],rtol=0,atol=.002) and task.get_info()==row['episode_info']
    elif name=='blocks_ranking_size':
        xy=[getattr(task,'block'+str(i)).get_pose().p for i in (1,2,3)]
        assert np.allclose(xy,row['initial_xyz'],rtol=0,atol=.002)
    elif row.get('layout'):
        layout=snap(task)
        assert [x[0] for x in layout]==[x[0] for x in row['layout']]
        # Wrist camera sensor entities start at the origin until the first
        # capture. Keep the arm links of the same names and all scene actors.
        for now,ref in zip(layout,row['layout']):
            if ref[0] in ('left_camera','right_camera') and not any(ref[1:]):continue
            assert np.allclose(now[1:],ref[1:],atol=.002,rtol=0),(now,ref)
    assert task.step_lim==limit,(task.step_lim,limit)
    return env,sub,task,limit

def episode(bank,seed,policy,path):
    from robots.robotwin.pi05 import policy_input
    from PIL import Image
    row=bank['by_seed'][str(seed)]
    t=time.time()
    env,sub,task,limit=reset_env(bank,seed,row)
    start=time.time()
    obs=[];states=[];given=[];chunks=[];calls=[];wait=0
    try:
        while True:
            view=task.get_obs()['observation']
            views={tag:{'rgb':view[key]['rgb']}for tag,key in [('head','head_camera'),('left_wrist','left_camera'),('right_wrist','right_camera')]}
            robot=env._robot_state(sub)
            obs.append(np.stack([v['rgb']for v in views.values()]))
            if task.eval_success or len(given)>=limit:break
            name=bank['task']
            inputs=policy_input(dict(views=views,robot_state=robot,task_language=row['text']))
            call=len(calls)+1
            noise=int.from_bytes(hashlib.sha256(f"{name}:{seed}:{call}".encode()).digest()[:8],"big")%(2**63-1)
            req=dict(task=name,seed=seed,call=call,noise_seed=noise)
            inputs['_collection_request']=req
            tt=time.time()
            result=policy.predict(inputs)
            wait+=time.time()-tt
            actions=result['action']
            assert result['request']==req and actions.shape==(50,14) and np.isfinite(actions).all()
            chunks.append(actions)
            calls.append(dict(start=len(given),noise=noise,batch=result['batch_id'],size=result['batch_size']))
            for action in actions:
                task.take_action(action.astype(np.float64),action_type='qpos')
                given.append(action)
                s=env._robot_state(sub)
                states.append(np.concatenate([s[k]for k in ('qpos_target14','arm_qpos_real12','left_tcp_pose','right_tcp_pose')]))
                assert task.take_action_cnt==len(given)
                if task.eval_success or len(given)>=limit:break
        end=time.time()
        path.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(path/'rollout.npz',issued14=np.asarray(given),state=np.array(states,dtype='f4'),proposals=np.array(chunks))
        np.savez_compressed(path/'rgb.npz',rgb=np.array(obs))
        save(path/'result.json',dict(task=bank['task'],seed=seed,language=row['text'],success=bool(task.eval_success),steps=len(given),limit=limit,
          started=t,ended=time.time(),reset=start-t,execution=end-start,policy_wall=wait,calls=calls,device=os.environ['CUDA_VISIBLE_DEVICES'],sha256=bank['sha256']))
        print('done',seed,len(given),bool(task.eval_success),time.time()-t,flush=True)
    finally:
        env.offload(clear_cache=False)
        if hasattr(env,'env')and hasattr(env.env,'env_thread_pool'):env.env.env_thread_pool.shutdown(wait=True)

def rollout(bankfile,out,todo):
    from size_solver_cache import enable_if_verified
    enable_if_verified(D.parents[3]/"solver-cache-verified.json")
    from robots.robotwin.pi05 import Pi05VLAClient
    from rpent.utils.rpc.http_rpc import HttpRpcClient
    client=Pi05VLAClient(HttpRpcClient('http://127.0.0.1:'+str(58310+int(os.environ['CUDA_VISIBLE_DEVICES']))))
    client.validate_contract()
    bank=read(bankfile)
    assert digest(bank['by_seed'])==bank['sha256']
    for seed in todo:
        path=out/('seed-'+str(seed))
        if (path/'result.json').exists():continue
        episode(bank,seed,client,path)
        gc.collect()
if __name__=='__main__':
    try:
        rollout(Path(sys.argv[1]),Path(sys.argv[2]),map(int,sys.argv[3:]))
        sys.stdout.flush();os._exit(0)
    except BaseException:
        traceback.print_exc();sys.stderr.flush();os._exit(1)
