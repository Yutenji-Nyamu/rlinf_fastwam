"""Collect matched style and recovery observations on the existing two RoboTwin render devices."""
import os,json,sys,time,traceback,hashlib,subprocess,resource
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
H=Path(__file__).resolve().parent
B=H.parents[3]
OUT=H/'frames152'
sys.path.insert(0,str(B/'ops'))
from size_runtime import AP,environment
read=lambda p:json.loads(p.read_bytes())
def recipes():
    rows=[]
    for r in read(H/'paired136.json')['rows']:
        s=r['seed']
        for name,where,order in [('fast','variants',['swift','fast']),('careful','variants',['careful','guarded']),('lift_high','high',['high90','high65','high40'])]:
            group=H/(where+'152')
            opts=read(group/f'{s}.json')
            tag=next((k for k in order if k in opts and opts[k].get('ok') and opts[k].get('win')),None)
            if tag is None:
                group=H/'extra152'
                opts=read(group/f'{s}-{name}.json')
                tag=next(k for k in opts if opts[k]['ok']and opts[k]['win'])
            rows.append(dict(style=name,seed=s,episode=r['episode'],key=f'{s}-{name}',tag=tag,path=f'{group.name}/{s}-{tag}.npz',**opts[tag]))
    for f in sorted(H.glob('more152-*.json')):
        for r in read(f):
            assert r['success']and r['stable']
            s=r['seed']
            rows.append(dict(style='recovery',seed=s,episode=-1,key=f'{s}-recovery',tag=r['ticket']['route'],path=f'more152/{s}.npz',n=r['steps'],stages=r['trace']['stages'],cut=r['ticket']['cut']))
    assert len(set(r['key']for r in rows))==len(rows)==110
    return rows

def shoot(row,display=None):
    import numpy as np
    from size_eval_episode import make_env,points,_camera_meta
    from robots.robotwin.recovery_capture import capture_before
    from size_screened_reset import setup_context
    from size_solver_cache import enable
    from group141 import renderer
    from robotwin.envs import vector_env
    from unittest.mock import patch
    wrap=renderer()
    seed=row['seed'];n=row['n'];cut=row.get('cut',0)
    with np.load(H/row['path'])as tape:
        if cut:cmds=np.vstack((tape['past'],tape['tape']));xyz=None
        else:
            cmds=tape['commands'][:n];xyz=tape['xyz'];row['events']=json.loads(str(tape['events']))
            assert row['events']['release'][0]<=n
    book=read(B/'public/cabinet-train-origin192-v1.json')
    entry=book['by_seed'][str(seed)]
    with patch.object(vector_env,'class_decorator',wrap(vector_env.class_decorator,dict(construction={},observations=[]),display)),setup_context(book,seed,True):
        env=make_env('put_object_cabinet','demo_clean',seed,os.environ['ROBOTWIN_ASSETS_PATH'],700)
        env.reset(env_idx=[0],env_seeds=[seed])
    sub=env._sub_env(0);task=sub.task
    assert task.get_info()==entry['episode_info'] and env._episode_status(sub)['actual_seed']==seed
    env.set_task_language(entry['text'])
    cam=_camera_meta(env._get_camera(sub,'head'))
    states=[env._robot_state(sub)['qpos_target14'].copy()]
    physical=[];pix=[];err=0
    starts=np.arange(cut,n) if cut else np.rint(np.linspace(0,n-1,40)).astype(int)
    for i,cmd in enumerate(cmds):
        assert not task.eval_success and task.take_action_cnt==i
        if i in starts:
            views=capture_before(env,sub,cam)
            assert np.allclose(views['qpos_target14'],states[-1],atol=1e-6)
            rgb=np.stack([views[k] for k in ('head','left_wrist','right_wrist')])
            assert rgb.dtype==np.uint8 and rgb.shape==(3,240,320,3) and (np.ptp(rgb,axis=(1,2,3))>0).all()
            pix.append(rgb.copy())
        task.take_action(cmd.copy(),action_type='qpos')
        st=env._robot_state(sub)
        states.append(st['qpos_target14'].copy())
        physical.append(np.r_[points(task).ravel(),st['left_tcp_pose'][:3],st['right_tcp_pose'][:3]])
        if xyz is not None:err=max(err,float(abs(xyz[i,:6]-physical[-1][:6]).max()))
    assert task.eval_success and task.take_action_cnt==n and len(pix)==len(starts)
    for _ in range(200):task.scene.step()
    assert task.check_success() and err<1e-5,err
    row.update(text=entry['text'],max_err=err,starts=starts.tolist())
    dest=OUT/(row['key']+'.npz')
    with dest.with_suffix('.tmp').open('wb')as f:
        np.savez(f,rgb=np.array(pix),q=np.asarray(states,dtype='f'),physical=np.array(physical),meta=json.dumps(row))
    dest.with_suffix('.tmp').replace(dest)
    print(row['key'],len(starts),err,flush=True)
    return env,task
def grouped(row):
    import fcntl
    sys.path.insert(0,str(H.parent/'native141'))
    key=row['key'];seed=row['seed']
    if (OUT/(key+'.npz')).exists():return
    from size_solver_cache import enable
    enable()
    if row.get('cut')or seed in (0,8,46,61):
        if seed!=929:
            shoot(row)
            return
        try:
            shoot(row)
            return
        except AssertionError:
            traceback.print_exc()
        for delay in (0,1,-1,2,-2,3,4,5):
            src=H/f'open152-{delay}.json'
            if not src.exists():continue
            d=read(src)
            if not d['ok'] or not d['stable']:continue
            try:
                shoot(dict(row,path=f'open152-{delay}.npz',n=d['steps'],shift=delay))
                return
            except AssertionError:traceback.print_exc()
        raise ValueError('no stable release')
    with (OUT/f'layout-{seed}.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:return
        held=[]
        skip=set(read(H/'skip152.json'))
        for rec in [row]+[r for r in recipes()if r['seed']==seed and r['key']!=key and not r.get('cut')]:
            target=OUT/(rec['key']+'.npz')
            if target.exists():continue
            if rec['key']!=key and rec['key']in skip:continue
            env,task=shoot(rec,held[0][1]if held else None)
            held.append((env,task))
            if len(held)>1:
                import numpy as np
                with np.load(OUT/(key+'.npz'))as x,np.load(target)as y:
                    same=np.array_equal(x['rgb'][0],y['rgb'][0])
                if not same:target.rename(target.with_suffix('.drift'));raise ValueError('initial views')
def collect(short):
    soft,hard=resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft<8192:resource.setrlimit(resource.RLIMIT_NOFILE,(min(8192,hard),hard))
    OUT.mkdir(exist_ok=True)
    pending=[r for r in recipes()if not (OUT/(r['key']+'.npz')).exists()]
    if short:pending=pending[:2]
    def lane(j):
        card=5+j%2
        env=environment(card)
        env.update(SIM_TWIN_TASK='put_object_cabinet',NUMBA_NUM_THREADS='1',RAYON_NUM_THREADS='1')
        env['PYTHONPATH']+=':'+str(B/'ops')+':'+str(H.parent/'eval143')
        assert read(Path(env['RLINF_OPENDW_GPU_SCOPE_MANIFEST']))['physical_gpu']==card
        for row in pending[j::8]:
            if (OUT/'pause').exists():break
            if (OUT/(row['key']+'.npz')).exists():continue
            t=time.monotonic()
            log=OUT/(row['key']+'.log')
            with log.open('wb')as f:
                proc=subprocess.run([AP,'-Bu',__file__,'shoot',json.dumps(row)],cwd=B/'rpent',env=env,stdout=f,stderr=subprocess.STDOUT)
            print(row['key'],card,round(time.monotonic()-t,1),proc.returncode,flush=True)
            if proc.returncode:
                print(log.read_text()[-850:],flush=True)
                if short:return
    with ThreadPoolExecutor(8)as pool:list(pool.map(lane,range(8)))
    print('frames152',len(list(OUT.glob('*.npz'))))
if __name__=='__main__':
    if sys.argv[1]=='shoot':
        try:grouped(json.loads(sys.argv[2]));os._exit(0)
        except Exception:traceback.print_exc();os._exit(1)
    else:collect(sys.argv[1]=='check')
