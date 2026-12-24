"""Add the missing terminal observations without substituting a teacher release."""
import sys,os,subprocess,json,time,traceback,hashlib
from pathlib import Path
M=Path(__file__).resolve().parent
G=M.parent
B=M.parents[3]
O=G/'carry169'
W=G/'handoff159'
def read(p):return json.loads(p.read_bytes())
def capture(seed,card,ids):
    import numpy as np
    sys.path.insert(0,str(G/'native141'))
    from size_eval_episode import make_env,points,_camera_meta
    from robots.robotwin.recovery_capture import capture_before
    from size_screened_reset import setup_context
    from size_solver_cache import enable
    from group141 import renderer
    from robotwin.envs import vector_env
    from unittest.mock import patch
    enable()
    assert os.environ['CUDA_VISIBLE_DEVICES']==str(card)
    scope=read(Path(os.environ['RLINF_OPENDW_GPU_SCOPE_MANIFEST']))
    assert scope['physical_gpu']==card and os.environ['LD_PRELOAD']==scope['marker_path']
    book=read(B/'public/cabinet-train-origin192-v1.json')
    entry=book['by_seed'][str(seed)]
    wrap=renderer();first=None;held=[]
    for j in ids:
        with np.load(O/f'{seed}-{j}-motion.npz') as a:
            meta=json.loads(str(a['meta']))
            n=meta['steps'];at=meta['at'];turn=meta['turn']
            actions=a['actions'];tcp=a['tcp'];world=a['world'];q=a['q']
        assert meta['success'] and meta['settled'] and turn==at+50
        with np.load(G/'carry168'/f'{seed}-{j}.npz')as z:
            last=z['rgb'][-1];anchor=z['rgb'][0];orig=json.loads(str(z['meta']))
        with patch.object(vector_env,'class_decorator',wrap(vector_env.class_decorator,dict(construction={},observations=[]),first)),setup_context(book,seed,True):
            env=make_env('put_object_cabinet','demo_clean',seed,os.environ['ROBOTWIN_ASSETS_PATH'],700)
            env.reset(env_idx=[0],env_seeds=[seed])
        sub=env._sub_env(0);task=sub.task
        if first is None:first=task
        held.append(env)
        assert task.get_info()==entry['episode_info'] and env._episode_status(sub)['actual_seed']==seed
        env.set_task_language(entry['text'])
        cam=_camera_meta(env._get_camera(sub,'head'))
        assert np.array_equal(cam['extrinsic_cv'],orig['head']['extrinsic_cv'])
        def wrists():return [_camera_meta(env._get_camera(sub,x))for x in ('left_wrist','right_wrist')]
        def photo():
            f=capture_before(env,sub,cam)
            return np.stack([f[x]for x in ('head','left_wrist','right_wrist')])
        wrist=[];rgb=[];prev=[];before=O/f'{seed}-wrist.npz'
        def to_json(x):return json.dumps(x,default=lambda y:np.asarray(y).tolist())
        for step in range(n+1):
            if step:task.take_action(actions[step-1].copy(),action_type='qpos')
            assert task.take_action_cnt==step
            st=env._robot_state(sub)
            assert np.array_equal(q[step],st['qpos_target14'])
            assert np.array_equal(world[step],points(task))
            assert np.allclose(tcp[step],np.stack([st[k+'_tcp_pose']for k in ('left','right')]),atol=1e-7)
            if step<at and not before.exists():
                task._update_render()
                prev.append(wrists())
            if step==at:
                assert np.array_equal(photo(),anchor)
                if prev:
                    assert len(prev)==at
                    with before.with_suffix('.tmp').open('wb')as f:np.savez_compressed(f,meta=to_json(prev))
                    before.with_suffix('.tmp').replace(before)
            if step==turn:
                test=photo()
                assert np.array_equal(test,last),float(abs(test.astype(int)-last).mean())
            if step>turn:
                rgb.append(photo());wrist.append(wrists())
            assert bool(task.eval_success)==(step==n)
        for _ in range(200):task.scene.step()
        assert task.check_success()
        out=O/f'{seed}-{j}-rgb.npz'
        with out.with_suffix('.tmp').open('wb')as f:
            np.savez_compressed(f,rgb=np.stack(rgb),meta=to_json(wrist),
                begin=turn+1,success=n,stable=True,join_equal=np.array([True,True]))
        out.with_suffix('.tmp').replace(out)
        print('recorded',seed,j,n,len(rgb),time.strftime('%T'),flush=True)
def main():
    import capture152 as src
    from run152 import JOBS
    directory=JOBS/'gar159-one'
    for seed in (340,201,144):
        for attempt in range(4):
            ids=[j for j in range(3)if not (O/f'{seed}-{j}-rgb.npz').exists()]
            if not ids:break
            if attempt:ids=ids[:1]
            for _ in range(420):
                rt=read(directory/'retention118.json')
                s=rt['latest'];q=read(G.parents[1]/'queue.json')
                if q['stage'] not in ('gar159_fill','gar159_train') or q.get('part')!=1:raise RuntimeError('queue changed')
                if q['stage']=='gar159_train' and s>=33500 and all((directory/f"train143-{rank}.json").is_file() and read(directory/f"train143-{rank}.json")["step"]>33500 for rank in (0,1)) and s in rt['full'] and (directory/'checkpoints'/f'global_step_{s}'/'size_complete.json').exists():
                    card=5
                    free=int(subprocess.check_output(['nvidia-smi','-i',str(card),'--query-gpu=memory.free','--format=csv,noheader,nounits']))
                    if free>=19000:break
                time.sleep(4)
            else:raise RuntimeError('no free window')
            env=src.environment(card)
            env.update(SIM_TWIN_TASK='put_object_cabinet',NUMBA_NUM_THREADS='1',RAYON_NUM_THREADS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
            env['PYTHONPATH']+=':'+str(B/'ops')+':'+str(G/'eval143')
            assert read(Path(env['RLINF_OPENDW_GPU_SCOPE_MANIFEST']))['physical_gpu']==card
            print('begin',time.strftime('%T'),s,card,seed,ids,free,flush=True)
            with open(O/f'{seed}-native.log','ab')as h:
                rc=subprocess.run([src.AP,'-Bu',__file__,'capture',str(seed),str(card),json.dumps(ids)],cwd=B/'rpent',env=env,stdout=h,stderr=subprocess.STDOUT,timeout=580).returncode
            print('exit',time.strftime('%T'),seed,ids,rc,flush=True)
            if rc and (len(ids)==1 or not (O/f'{seed}-{ids[0]}-rgb.npz').exists()):raise RuntimeError(seed)
        assert all((O/f'{seed}-{j}-rgb.npz').exists() for j in range(3))
if __name__=='__main__':
    if sys.argv[1]=='capture':
        try:capture(int(sys.argv[2]),int(sys.argv[3]),json.loads(sys.argv[4]));os._exit(0)
        except Exception:traceback.print_exc();os._exit(1)
    else:main()
