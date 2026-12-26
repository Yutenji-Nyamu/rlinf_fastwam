"""Capture the extra order variants after an exclusive GPU 6 handoff."""
from pathlib import Path
import json,os,time,sys,shutil,hashlib,subprocess,traceback
from concurrent.futures import ThreadPoolExecutor
D=Path(__file__).resolve().parent
M=D.parent
G=M.parent
B=M.parents[3]
O=D/'frames'
sys.path.insert(0,str(M))
from order181replay import read,save,cases
import numpy as np

def capture(key):
    scope=read(Path(os.environ['RLINF_OPENDW_GPU_SCOPE_MANIFEST']))
    assert scope['physical_gpu']==6 and scope['marker_path']==os.environ['LD_PRELOAD']
    assert os.environ['CUDA_VISIBLE_DEVICES']=='6'
    sys.path.insert(0,str(G/'native141'))
    from size_eval_episode import make_env,points,_camera_meta
    from robots.robotwin.recovery_capture import capture_before
    from size_screened_reset import setup_context
    from size_solver_cache import enable
    enable()
    r=read(D/'cpu'/(key+'.json'))
    seed=r['seed']; n=r['n']
    with np.load(D/'cpu'/(key+'.npz'))as raw:
        act=raw['commands'];q=raw['q'];physical=raw['physical']
        e=json.loads(str(raw['events']));text=str(raw['text'])
    from order181prefix import reuse
    ref,t=reuse(M/'dense158',seed,act,q,physical)
    saved=0
    assert r['success'] and r['stable'] and len(act)==n
    book=read(B/'public/cabinet-train-origin192-v1.json')
    entry=book['by_seed'][str(seed)]
    with setup_context(book,seed,True):
        env=make_env('put_object_cabinet','demo_clean',seed,os.environ['ROBOTWIN_ASSETS_PATH'],700)
        env.reset(env_idx=[0],env_seeds=[seed])
    sub=env._sub_env(0);task=sub.task
    assert task.get_info()==entry['episode_info'] and env._episode_status(sub)['actual_seed']==seed
    env.set_task_language(entry['text'])
    cam=_camera_meta(env._get_camera(sub,'head'))
    out=O/key;out.mkdir(exist_ok=True)
    from numpy.lib.format import open_memmap
    rgb=open_memmap(out/'rgb.tmp',mode='w+',dtype='uint8',shape=(n,3,240,320,3))
    world=[];observed=[];start=time.monotonic()
    for i in range(n+1):
        st=env._robot_state(sub)
        observed.append(st['qpos_target14'].copy())
        world.append(np.r_[points(task).ravel(),st['left_tcp_pose'][:3],st['right_tcp_pose'][:3],st['left_gripper'],st['right_gripper']])
        if i==n:break
        assert not task.eval_success
        if ref is not None:
            assert np.array_equal(observed[-1],q[i]) and np.array_equal(world[-1][:6],physical[i].ravel())
        if ref is not None and 0<i<t:
            rgb[i]=ref[i]
            saved+=1
        else:
            view=capture_before(env,sub,cam)
            rgb[i]=np.stack([view[v] for v in ('head','left_wrist','right_wrist')])
            if ref is not None and not np.array_equal(rgb[i],ref[i]):
                assert not saved,'different pixels at the prefix boundary'
                ref=None
            if i==t:ref=None
        assert all(np.ptp(u) for u in rgb[i])
        task.take_action(act[i].copy(),action_type='qpos')
        if i%50==0:print(i,n,time.monotonic()-start,flush=True)
    observed=np.asarray(observed,dtype='f');world=np.asarray(world)
    err=float(abs(world[:,:6]-physical.reshape((n+1,-1))).max())
    assert np.array_equal(q,observed) and task.eval_success
    for _ in range(200):task.scene.step()
    assert task.check_success()
    rgb.flush();del rgb
    os.replace(out/'rgb.tmp',out/'rgb.npy')
    np.save(out/'q.npy',observed)
    np.savez_compressed(out/'execution.npz',commands=act,full_state=world,full_q=observed)
    row=dict(r,key=key,split='candidate',text=text,events=e,starts=list(range(n)),stop=n,
             cut=0,style='follow',reused=saved,world_error=err,control=hashlib.sha256(act.tobytes()).hexdigest())
    save(out/'pass.json',row)

def main():
    # Do not inherit the CPU physics driver's deliberately disabled Vulkan settings.
    for var in ('VK_DRIVER_FILES','VK_ICD_FILENAMES','CUDA_VISIBLE_DEVICES','NVIDIA_VISIBLE_DEVICES'):
        if os.environ.get(var,'') in ('','none','/dev/null'):os.environ.pop(var,None)
    import capture152 as src
    O.mkdir(exist_ok=True)
    env=src.environment(6)
    env.update(SIM_TWIN_TASK='put_object_cabinet',NUMBA_NUM_THREADS='1',RAYON_NUM_THREADS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    env['PYTHONPATH']+=':'+str(B/'ops')+':'+str(G/'eval143')
    scope=read(Path(env['RLINF_OPENDW_GPU_SCOPE_MANIFEST']))
    assert env['CUDA_VISIBLE_DEVICES']=='6' and scope['physical_gpu']==6 and scope['marker_path']==env['LD_PRELOAD']
    uuid,used,active=[x.strip()for x in subprocess.check_output(['nvidia-smi','-i','6','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(',')]
    print('gpu6',uuid==scope['gpu_uuid'],used,active,flush=True)
    assert uuid==scope['gpu_uuid'] and int(used)<200 and int(active)==0
    assert not (D/'capture6_done.json').exists()
    assert shutil.disk_usage(O).free>40*2**30
    def run(key):
        if (O/key/'pass.json').exists():return 0
        print('start',time.strftime('%T'),key,flush=True)
        with (O/(key+'.log')).open('a')as h:
            rc=subprocess.call([src.AP,'-Bu',__file__,'capture',key],cwd=B/'rpent',env=env,stdout=h,stderr=subprocess.STDOUT,timeout=1450)
        print('done',time.strftime('%T'),key,rc,flush=True)
        return rc
    with ThreadPoolExecutor(12)as pool:
        files={}
        rows=list(cases())
        wanted=[(s,o)for i,(s,*_)in enumerate(rows)for o in (['OGLP','GLOP','TOGETHER']if i<10 else ['OGLP','GLOP'])]
        assert len(wanted)==78
        start=time.monotonic()
        while True:
            for s,o in wanted:
                if (s,o)in files:continue
                for dx in ('','_4','_8','_14'):
                    k=f'{s}-{o}{dx}';f=D/'cpu'/(k+'.json')
                    if not f.is_file():continue
                    r=read(f)
                    if not(r['success']and r['stable']):continue
                    with np.load(f.with_suffix('.npz'))as z:
                        e=json.loads(str(z['events']));w=z['physical'];p=e['release'][0]-1
                        if np.linalg.norm(w[p,0,:2]-w[p,1,:2])>.065 or (w[p,0,2]-w[p,1,2])<.08:continue
                    files[s,o]=pool.submit(run,k)
                    break
            if len(files)==len(wanted)or time.monotonic()-start>530:break
            if sum(f.done() and f.result()!=0 for f in files.values())>=3:break
            time.sleep(4)
    rows=[read(p)for p in sorted(O.glob('*/pass.json'))]
    save(O/'candidates.json',rows)
    save(D/'capture6_done.json',dict(done=True,total=len(wanted),submitted=len(files),captured=len(rows),starts=sum(r['stop']for r in rows)))
if __name__=='__main__':
    if sys.argv[1]=='capture':
        try:capture(sys.argv[2]);os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
    elif sys.argv[1]=='run6':main()
