"""Capture only the teacher suffix of CPU-verified route142 tapes. Explicit physical cards only."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys,os,json,subprocess,argparse,time,traceback,hashlib,zipfile

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parents[3]
sys.path.insert(0,str(BASE/'ops'))
from size_runtime import AP,environment
CAM=('head','left_wrist','right_wrist')


def capture(key,out,record):
    import numpy as np
    from size_eval_episode import make_env,points,_camera_meta
    from robots.robotwin.recovery_capture import capture_before
    from size_screened_reset import setup_context
    from size_solver_cache import enable
    enable()
    tape=ROOT/'tapes'/(key+'.npz')
    with np.load(tape,allow_pickle=False) as data:
        cmds=data['commands']
        obs=data['sensors']
        info=json.loads(str(data['meta']))
    assert key==info['trace'] and info['job']==record and record['keep']
    seed=info['seed']
    job=info['job']
    cut=job['cut']
    assert len(cmds)==job['end'] and len(obs)==len(cmds)+1
    bank=json.loads((BASE/'public/cabinet-train-origin192-v1.json').read_bytes())
    entry=bank['by_seed'][str(seed)]
    with setup_context(bank,seed,True):
        env=make_env('put_object_cabinet','demo_clean',seed,os.environ['ROBOTWIN_ASSETS_PATH'],700)
        env.reset(env_idx=[0],env_seeds=[seed])
    sub=env._sub_env(0)
    task=sub.task
    assert task.get_info()==entry['episode_info'] and env._episode_status(sub)['actual_seed']==seed
    assert np.abs(points(task).ravel()-obs[0,:6]).max()<1e-5
    env.set_task_language(entry['text'])
    camera=_camera_meta(env._get_camera(sub,'head'))
    pix={k:np.empty((len(cmds)-cut,240,320,3),np.uint8) for k in CAM}
    err=0.
    actual=np.empty_like(obs)
    actual[0]=obs[0]
    prefix_err=0.
    for i,cmd in enumerate(cmds):
        assert task.take_action_cnt==i and not task.eval_success
        if i>=cut:
            views=capture_before(env,sub,camera)
            assert np.array_equal(views['qpos_target14'],actual[i,-14:])
            for k in CAM:
                frame=np.asarray(views[k])
                assert frame.dtype==np.uint8 and frame.shape==(240,320,3) and frame.max()>frame.min()
                pix[k][i-cut]=frame
        task.take_action(cmd.copy(),action_type='qpos')
        st=env._robot_state(sub)
        v=np.r_[points(task).ravel(),st['left_tcp_pose'][:3],st['right_tcp_pose'][:3],
                st['left_gripper'],st['right_gripper'],st['qpos_target14']]
        err=max(err,float(abs(v-obs[i+1]).max()))
        actual[i+1]=v
        if i<cut:
            prefix_err=err
            assert err<1e-5,(key,i,err)
        else:
            diff=np.abs(v-obs[i+1])
            if float(diff.max())>1e-5 and (i-cut<2 or i+1==len(cmds)):
                print('state_diff',i,diff[:14],diff[14:].max(),flush=True)
    assert task.eval_success and task.take_action_cnt==len(cmds)
    receipt=dict(trace=key,seed=seed,text=entry['text'],cut=cut,end=len(cmds),max_error=err,prefix_error=prefix_err,
                 channel_error=np.max(abs(actual-obs),axis=0).tolist(),
                 sha256=hashlib.sha256(tape.read_bytes()).hexdigest())
    with out.with_suffix('.tmp').open('wb') as f:
        np.savez(f,**pix,state=actual[cut:-1,-14:].astype('f'),action=actual[cut+1:,-14:].astype('f'),
                 meta=json.dumps(receipt))
    out.with_suffix('.tmp').replace(out)
    print('receipt',receipt,flush=True)
    os._exit(0)


def valid(out,key):
    if not out.is_file():return False
    try:
        with zipfile.ZipFile(out) as z:
            if z.testzip() is not None:return False
            if set(z.namelist())!={name+'.npy' for name in (*CAM,'state','action','meta')}:return False
            signature=hashlib.sha256((ROOT/'tapes'/(key+'.npz')).read_bytes()).hexdigest()
            return signature.encode('utf-32le') in z.read('meta.npy')
    except (OSError,KeyError,zipfile.BadZipFile):
        return False


def run():
    import resource
    soft,hard=resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft!=resource.RLIM_INFINITY and soft<8192:
        resource.setrlimit(resource.RLIMIT_NOFILE,(8192 if hard==resource.RLIM_INFINITY else min(8192,hard),hard))
    p=argparse.ArgumentParser()
    p.add_argument('--cards',required=True)
    p.add_argument('--limit',type=int)
    p.add_argument('--worker')
    p.add_argument('--list',action='store_true')
    p.add_argument('--max-seconds',type=int)
    p.add_argument('--lanes-per-card',type=int,choices=(1,2,4),default=1)
    opt=p.parse_args()
    cards=list(map(int,opt.cards.split(',')))
    assert len(cards)==len(set(cards)) and set(cards)<={5,6}
    rows=json.loads((ROOT/'route142_jobs.json').read_bytes())
    active={k:v for k,v in rows.items() if v['keep']}
    assert len(active)==len({k.split('_')[-1] for k in active})==19
    dest=ROOT/'cameras'
    if opt.worker:
        assert len(cards)==1 and int(os.environ['CUDA_VISIBLE_DEVICES'])==cards[0]
        scope=json.loads(Path(os.environ['RLINF_OPENDW_GPU_SCOPE_MANIFEST']).read_bytes())
        assert scope['physical_gpu']==cards[0]
        import fcntl
        with (dest/(opt.worker+'.lock')).open('ab') as guard:
            fcntl.flock(guard,fcntl.LOCK_EX)
            target=dest/(opt.worker+'.npz')
            if valid(target,opt.worker):return
            capture(opt.worker,target,active[opt.worker])
    short=next(k for k,v in active.items() if v['route']=='release')
    carry=next(k for k,v in active.items() if v['route']=='place')
    order=[short,carry]+[k for k in active if k not in (short,carry)]
    if opt.limit:order=order[:opt.limit]
    print('order',order,flush=True)
    if opt.list:return
    dest.mkdir(exist_ok=True)
    deadline=time.monotonic()+opt.max_seconds if opt.max_seconds else None
    # Compact before sharding so a restart can spread remaining work evenly over all lanes.
    todo=[key for key in order if not valid(dest/(key+'.npz'),key)]
    lanes=len(cards)*opt.lanes_per_card
    def worker(j):
        card=cards[j%len(cards)]
        env=environment(card)
        env['PYTHONPATH']+=os.pathsep+str(BASE/'ops')
        env['SIM_TWIN_TASK']='put_object_cabinet'
        pending=todo[j::lanes]
        retry=set()
        misses=0
        for key in pending:
            out=dest/(key+'.npz')
            if valid(out,key):
                print('verified',key,flush=True)
                continue
            if deadline and time.monotonic()>deadline:break
            assert (ROOT/'tapes'/(key+'.npz')).is_file(),key
            t=time.monotonic()
            log=dest/(key+'.log')
            with log.open('ab') as f:
                proc=subprocess.run([AP,'-Bu',str(__file__),'--cards',str(card),'--worker',key],
                      env=env,cwd=BASE/'rpent',stdout=f,stderr=subprocess.STDOUT)
            if not valid(out,key):
                print('missing',key,proc.returncode,log.read_bytes()[-800:],flush=True)
                misses+=1
                if misses>=2:break
                if key not in retry:
                    pending.append(key)
                    retry.add(key)
                continue
            misses=0
            print('captured',key,card,round(time.monotonic()-t,2),flush=True)
    with ThreadPoolExecutor(lanes) as pool:
        list(pool.map(worker,range(lanes)))
    missing=[key for key in order if not valid(dest/(key+'.npz'),key)]
    print('remaining',len(missing),missing,flush=True)
    if missing:raise RuntimeError('Incomplete capture, rerun to resume verified episodes')

if __name__=='__main__':
    try:run()
    except Exception:
        traceback.print_exc()
        os._exit(1)
