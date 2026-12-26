"""Run the actual action tape in the native simulator. Capture the three cameras at every control step."""
from world182 import *
from select182 import trajectory,common
from frames182 import Pixels,Tape
import resource,traceback,hashlib,zstandard as zstd,fcntl,contextlib
from collections import defaultdict
RENDER=[]
CAM=['head_camera','left_camera','right_camera']
def camera_frame(task,display,capture):
    # Only scenes with the same seed and assets share a warm renderer.
    if display is task:
        task._update_render()
    elif capture:
        from display141 import paint
        paint(task,display,{})
    else:
        display.cameras.update_wrist_camera(task.robot.left_camera.get_pose(),task.robot.right_camera.get_pose())
        display.scene.update_render()
    view=display.cameras.get_config()
    if not capture:return view,None
    display.cameras.update_picture()
    colors=display.cameras.get_rgb()
    return view,np.stack([colors[c]['rgb']for c in CAM])
def same_source(row,rec,prefixes):
    candidate=None;n=0
    for d,j in prefixes:
        if (row['t'],row['seed'])!=j:continue
        prev=np.load(d/'execution.npz')
        end=min(int(common([rec['act'],prev['act']])),len(rec['act'])-1,len(prev['act'])-1)
        if end<=max(4,n):continue
        if all(np.array_equal(prev[k][:end+1],rec[k][:end+1])for k in ('q','w')):
            candidate=d;n=end
    return candidate,n
def capture(r,refs,scenes):
    t=r['t'];key=r['key'];meta=read(root(t,r['i'])/'meta.json')
    data=A/'frames'/key;ref=None;z=dict(np.load(trajectory(r)))
    assert r['control']==hashlib.sha256(z['act'].tobytes()).hexdigest()
    assert meta['seed']==r['seed'] and meta['text']==r['text']
    n=len(z['act']);assert n==r['n']
    dst,ncopy=same_source(r,z,refs) if not (data/'no-reuse').exists() else (None,0)
    if dst:
        ref=Pixels(dst);digest=np.load(dst/'views.npy')
    from robots.robotwin.collection_rendering import configure_collection_cameras
    begin=time.monotonic();ep=make(t,r['seed'],meta['params'],False)
    task=ep.task
    if not RENDER:RENDER.append(task.renderer)
    profile=configure_collection_cameras(task.cameras)
    assert profile['spp'] in (4,8,32)
    if not scenes:scenes.append((t,r['seed'],ep))
    assert scenes[0][:2]==(t,r['seed'])
    display=scenes[0][2].task
    ep.env.set_task_language(r['text'])
    assert task.get_info()==meta['params'] and not task.crazy_random_light
    step=lambda:None
    proof=A/'branch-pass.json'
    if proof.is_file() and t in read(proof)['allow']:
        from preview182 import activate
        from fast156 import PlannerCache
        step=activate(task,PlannerCache())
    writes=Tape(data);setup=time.monotonic()-begin
    render=record=physical=0.;saved=0;cal=[];state_list=[]
    qerr=werr=0.
    try:
        for k in range(n+1):
            before=time.monotonic()
            q,w=world(ep)
            qerr=max(qerr,float(np.max(abs(q-z['q'][k]))));werr=max(werr,float(np.max(abs(w-z['w'][k]))))
            assert qerr<1e-5 and werr<1e-5,(key,k,qerr,werr)
            st=state(ep)
            state_list.append(np.concatenate([st[x]for x in ['arm_qpos_real12','left_tcp_pose','right_tcp_pose']]))
            if k==n:break
            assert not task.eval_success
            cached=ref is not None and 0<k<ncopy
            view,rgb=camera_frame(task,display,not cached)
            if cached:
                writes.take(blob=ref.record(k),hashcode=digest[k].tobytes());saved+=1
            else:
                before_record=time.monotonic()
                render+=before_record-before
                if ref and k in (0,ncopy)and not np.array_equal(rgb,ref[k]):
                    if saved:
                        (data/'no-reuse').touch()
                        raise ValueError('prefix mismatch '+key)
                    ref.close();ref=None
                writes.take(image=rgb)
                record+=time.monotonic()-before_record
            if not k:intrinsic=np.stack([view[c]['intrinsic_cv']for c in CAM])
            cal.append(np.stack([view[c]['extrinsic_cv']for c in CAM]))
            tp=time.monotonic()
            with patch.object(task,'_update_render',step):
                task.take_action(z['act'][k].copy(),action_type='qpos')
            physical+=time.monotonic()-tp
            if k%40==0:print('frame',key,k,n,saved,round(time.monotonic()-begin,3),flush=True)
        assert task.eval_success and task.take_action_cnt==n
        for _ in range(200):task.scene.step()
        assert task.check_success()
        _,later=world(ep)
        assert np.max(abs(later-z['after']))<1e-5
        io=writes.finish();assert io['frames']==n
        np.save(data/'q.npy',z['q'])
        np.savez_compressed(data/'execution.npz',**z,robot=np.asarray(state_list),extrinsic=np.stack(cal),intrinsic=intrinsic)
        elapsed=time.monotonic()-begin
        r={**r,**io,'qerr':qerr,'werr':werr,'reuse':saved,'measured':n-saved,'prefix':dst.name if saved else '',
           'spp':profile['spp'],'display_reuse':display is not task,
           'setup_s':setup,'render_s':render,'pack_s':record,'step_s':physical,'seconds':elapsed,'done_at':time.time()}
        write(data/'pass.json',r)
        print('done',key,n,saved,round(elapsed,3),flush=True)
        refs.append((data,(r['t'],r['seed'])))
    finally:
        if ref:ref.close()
        writes.f.close()
        if display is not task:close(ep);gc.collect()

def worker(wave):
    from size_solver_cache import enable
    soft,hard=resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft<8192:resource.setrlimit(resource.RLIMIT_NOFILE,(min(8192,hard)if hard>0 else 8192,hard))
    sys.path.append(str(A.parents[1]/'native141'))
    enable()
    manifest=read(Path(os.environ['RLINF_OPENDW_GPU_SCOPE_MANIFEST']))
    assert manifest['physical_gpu']in (5,6) and os.environ['CUDA_VISIBLE_DEVICES']==str(manifest['physical_gpu'])
    assert manifest['marker_path']==os.environ['LD_PRELOAD']
    from vulkan182 import init_sapien
    init_sapien(wave)
    jobs=read(wave/'jobs.json')
    rows={r['key']:r for r in read(A/read(wave/'config.json')['pool'])['items']}
    while not(wave/'stop').exists() and not(A/'hold.frames').exists():
        with (wave/'next').open('r+')as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            i=int(f.read())
            if i>=len(jobs):return
            f.seek(0);f.write(str(i+1));f.truncate();f.flush()
        refs=[];scenes=[]
        for key in jobs[i]:
            if (wave/'stop').exists()or(A/'hold.frames').exists():return
            r=rows[key];p=A/'frames'/key
            if (p/'pass.json').exists():
                assert read(p/'pass.json')['control']==r['control']
                refs.append((p,(r['t'],r['seed'])));continue
            print('claim',key,i,os.getpid(),time.time(),flush=True)
            capture(r,refs,scenes)
        if scenes:
            close(scenes[0][2]);scenes.clear();gc.collect()
if __name__=='__main__':
    resource.setrlimit(resource.RLIMIT_CORE,(0,resource.getrlimit(resource.RLIMIT_CORE)[1]))
    try:worker(Path(sys.argv[1]));sys.stdout.flush();os._exit(0)
    except BaseException:traceback.print_exc();sys.stderr.flush();os._exit(1)
