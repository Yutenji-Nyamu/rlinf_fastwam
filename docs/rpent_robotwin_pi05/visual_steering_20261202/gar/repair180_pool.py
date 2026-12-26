"""GPU 5 replay of eligible 90k recoveries. Keep the roll-in and every recovery RGB/action."""
from pathlib import Path
import os,sys,subprocess,json,time,hashlib,traceback
M=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(M))
G=M.parent
B=M.parents[3]
Z=Path(__file__).resolve().parent
O=Z/'newpool180'
read=lambda p:json.loads(p.read_bytes())

def capture(path):
    import numpy as np
    with np.load(path) as raw:
        act=raw['commands'];q=raw['q'];state=raw['world'];ticket=json.loads(str(raw['meta']))
    seed=ticket['seed'];cut=ticket['cut'];n=ticket['n']
    assert ticket['ok'] and ticket['hold'] and ticket['err']==0 and n==len(act)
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
    with setup_context(book,seed,True):
        env=make_env('put_object_cabinet','demo_clean',seed,os.environ['ROBOTWIN_ASSETS_PATH'],700)
        env.reset(env_idx=[0],env_seeds=[seed])
    sub=env._sub_env(0);task=sub.task
    assert task.get_info()==entry['episode_info'] and env._episode_status(sub)['actual_seed']==seed
    env.set_task_language(entry['text'])
    cam=_camera_meta(env._get_camera(sub,'head'))

    out=O/path.stem;out.mkdir(exist_ok=True)
    from numpy.lib.format import open_memmap
    rgb=open_memmap(out/'rgb.tmp',mode='w+',dtype='uint8',shape=(n-cut,3,240,320,3))
    world=[]; observed_q=[]
    for i in range(n+1):
        st=env._robot_state(sub)
        observed_q.append(st['qpos_target14'].copy())
        world.append(np.r_[points(task).ravel(),st['left_tcp_pose'][:3],st['right_tcp_pose'][:3],st['left_gripper'],st['right_gripper']])
        if i<=cut:
            assert np.array_equal(q[i],observed_q[-1])
            assert np.allclose(world[-1],state[i],rtol=0,atol=1.e-7)
        if i==n:break
        assert not task.eval_success
        if i>=cut:
            view=capture_before(env,sub,cam)
            rgb[i-cut]=np.stack([view[v] for v in ('head','left_wrist','right_wrist')])
            assert all(u.ptp() if hasattr(u,'ptp') else np.ptp(u) for u in rgb[i-cut])
        task.take_action(act[i].copy(),action_type='qpos')
    obs_q=np.asarray(observed_q); world=np.stack(world)
    delta=abs(world-state).max(0); print("delta",delta,flush=True)
    assert task.eval_success
    for _ in range(200):task.scene.step()
    assert task.check_success()
    rgb.flush();del rgb
    os.replace(out/'rgb.tmp',out/'rgb.npy')
    np.save(out/'q.npy',obs_q[cut:].astype('f'))
    np.savez_compressed(out/'execution.npz',prefix=act[:cut],commands=act[cut:],full_state=world,full_q=obs_q)
    row=dict(ticket,key=path.stem,split='diagnosis',text=entry['text'],starts=list(range(n-cut)),stop=n-cut,source_start=cut,style='recovery',is_candidate=True,stages_rebased=[[t-cut,k]for t,k in ticket['stages']],origin='gar174',world_delta=delta.tolist(),q_error=float(abs(obs_q-q).max()))
    assert np.load(out/'q.npy').shape==(n-cut+1,14)
    assert np.load(out/'rgb.npy',mmap_mode='r').shape==(n-cut,3,240,320,3)
    (out/'pass.json').write_text(json.dumps(row))
def main():
    import capture152 as src
    O.mkdir(exist_ok=True)
    env=src.environment(5)
    env.update(SIM_TWIN_TASK='put_object_cabinet',NUMBA_NUM_THREADS='1',RAYON_NUM_THREADS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    env['PYTHONPATH']+=':'+str(B/'ops')+':'+str(G/'eval143')
    assert env['CUDA_VISIBLE_DEVICES']=='5' and read(Path(env['RLINF_OPENDW_GPU_SCOPE_MANIFEST']))['marker_path']==env['LD_PRELOAD']
    from concurrent.futures import ThreadPoolExecutor
    def run(f):
        if (O/f.stem/'pass.json').exists():return 0
        print('start',time.strftime('%T'),f.name,flush=True)
        with (O/(f.stem+'.log')).open('a')as h:
            rc=subprocess.call([src.AP,'-Bu',__file__,'capture',str(f)],cwd=B/'rpent',env=env,stdout=h,stderr=subprocess.STDOUT,timeout=2400)
        print('done',time.strftime('%T'),f.name,rc,flush=True)
        return rc
    used,active=map(int,subprocess.check_output(['nvidia-smi','-i','5','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(','))
    assert used<200 and active==0,(used,active)
    workers=8
    started=time.monotonic();scheduled={}
    with ThreadPoolExecutor(workers) as pool:
        while True:
            files=sorted((Z/'repairs').glob('*.npz'),key=lambda x:-x.stat().st_size)
            for f in files:
                if f.stem not in scheduled and f.stat().st_mtime<time.time()-2:scheduled[f.stem]=pool.submit(run,f)
            if len(scheduled)==19 or time.monotonic()-started>500:break
            time.sleep(3)
    for f in scheduled.values():print('status',f.result())
    rows=[read(u)for u in sorted(O.glob('*/pass.json'))]
    (O/'candidates.json').write_text(json.dumps(rows))
    print(len(rows),sum(r['stop'] for r in rows))
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='capture':
        try:capture(Path(sys.argv[2]));os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
    else:main()
