"""Re-render both sides on the native simulator, one RGB per action. Preserve the first terminal frame."""
import json, os, sys, time, hashlib, subprocess, resource
from pathlib import Path
from types import SimpleNamespace
here=Path(__file__).resolve().parent
g=here.parent
B=here.parents[3]
sel=g/'one-selection143'
out=here/'unmarked148'
sys.path.insert(0,str(B/'ops'))
from size_runtime import AP,environment
def load(f):
    return json.loads(f.read_bytes())
def log(f,v):
    f.with_suffix('.tmp').write_text(json.dumps(v,indent=1))
    f.with_suffix('.tmp').replace(f)
def record(folder,stem,snapshot=None):
    import numpy as np
    from record142_dense import native
    from size_solver_cache import enable
    enable()
    import record142
    result=load(folder/'result.json')
    a=SimpleNamespace(card=int(os.environ['CUDA_VISIBLE_DEVICES']),base=B)
    init,_,_,tr=record142.compact(folder,result)
    n=result['steps']
    with np.load(folder/'scorer.npz') as data:gt=data['step_xyz_tcp_grip_qpos'][:,1:]
    ep,points,observe=native(a,init)
    camera=ep.env._get_camera(ep.sub,'head')
    archive={int(f.stem.split('-')[-1]):f for f in folder.glob('input-*.npz')}
    archive[n]=folder/'terminal142.npz'
    diff={};err=0.;commands=tr['issued14']
    frames=np.empty((n+1,240,320,3),np.uint8)
    for t in range(n+1):
        if t:
            ep.task.take_action(commands[t-1].copy(),action_type='qpos')
            st=ep.env._robot_state(ep.sub)
            live=np.r_[points(ep.task).ravel(),st['left_tcp_pose'][:3],st['right_tcp_pose'][:3],
                       st['left_gripper'],st['right_gripper'],st['qpos_target14']]
            e=float(abs(live-gt[t-1]).max())
            assert e<1e-5 and bool(ep.task.eval_success)==bool(t==n and result['native_success']),(t,e)
            err=max(e,err)
        if snapshot is not None:
            if t<snapshot:continue
            views=observe()
            np.savez(here/f'fresh-{stem}-{t}.npz',model_head=views['head']['rgb'],
                    wrists=np.stack([views[k]['rgb'] for k in ('left_wrist','right_wrist')]),
                    state=live[-14:].astype('f'),err=err)
            print('verified observation',stem,t,err,flush=True)
            os._exit(0)
        ep.task._update_render()
        camera.take_picture()
        head=(camera.get_picture('Color')[:,:,:3]*255).clip(0,255).astype('uint8')
        assert head.shape==frames.shape[1:] and head.dtype==np.uint8
        frames[t]=head
        if t in archive:
            with np.load(archive[t]) as data:ref=data['head' if t==n else 'model_head']
            d=abs(head.astype('i2')-ref)
            diff[t]=[int(d.max()),float(d.mean()),int(np.count_nonzero(d))]
            if t==0:print('head0',stem,diff[0],time.time(),flush=True)
        if t%100==0:print('step',t,time.time(),flush=True)
    assert len(archive)==result['calls']+1 and len(archive)==len(diff)
    path=out/(stem+'.rgb')
    frames.tofile(path)
    log(out/(stem+'.json'),dict(id=stem,seed=result['seed'],n=n,success=result['native_success'],
        compared=len(gt)*28,maximum=err,frames=len(frames),rgb_diff=diff,
        sha256=hashlib.sha256(commands.tobytes()).hexdigest()))
    print('verified',stem,err,len(diff),max(v[1] for v in diff.values()),flush=True)
    os._exit(0)

def encode(key):
    info=[load(out/(key+'-'+str(i)+'.json'))for i in range(2)]
    n=max(x['frames']for x in info)
    target=here/('clean-'+key+'.mp4')
    temp=target.with_suffix('.part.mp4')
    args=['/usr/bin/ffmpeg','-nostdin','-v','error','-y','-filter_complex_threads','2']
    paths=[]
    for x in info:
        f=out/(x['id']+'.rgb')
        assert f.stat().st_size==x['frames']*240*320*3
        args+=['-f','rawvideo','-pix_fmt','rgb24','-s','320x240','-framerate','25','-i',str(f)]
        paths.append(f)
    filt=';'.join(f'[{i}:v]tpad=stop_mode=clone:stop={n-x["frames"]}[s{i}]'for i,x in enumerate(info))
    args+=['-filter_complex',filt+';[s0][s1]hstack=inputs=2:shortest=1[out]','-map','[out]','-an','-c:v','libx264',
           '-crf','12','-preset','medium','-threads','2','-pix_fmt','yuv420p','-movflags','+faststart',str(temp)]
    subprocess.run(args,check=True,env={'PATH':'/usr/bin:/bin','LC_ALL':'C'})
    temp.replace(target)
    log(here/('clean-'+key+'.json'),dict(id=key,fps=25,frames=n,bytes=target.stat().st_size,
         sha256=hashlib.sha256(target.read_bytes()).hexdigest(),sides=info))
    for f in paths:f.unlink()
    print('DONE',key,n,flush=True)
def main():
    soft,hard=resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft<8192:resource.setrlimit(resource.RLIMIT_NOFILE,(min(8192,hard),hard))
    labels={(s['step'],s['mode']):s['label'] for s in load(sel/'candidates-all.json')}
    if sys.argv[1]=='capture':
        import numpy as np
        key=sys.argv[2]
        fact=here/'contacts148'/(key+'.npy')
        if fact.exists() and np.load(fact)[-1,14]==3:
            print('held on both sides, no new retry label',key)
            return
        sys.path.insert(0,str(g/'recovery142'))
        import route142_capture as cap
        cap.ROOT=here
        key=sys.argv[2]
        with np.load(here/'tapes'/(key+'.npz')) as z:row=json.loads(str(z['meta']))
        assert row['trace']==key and row['rise']>=80
        cap.capture(key,here/'cameras'/(key+'.npz'),row['job'])
        return
    if sys.argv[1]=='worker':
        key,i=sys.argv[2:]
        w,seed=map(int,key.split('-'))
        if i=='3':
            record(sel/'rollouts'/labels[w*1000,'guided-k0']/'formal/A'/f'seed-{seed}',key,141)
        record(sel/'rollouts'/labels[w*1000,['guided-k0','reactive'][int(i)]]/'formal/A'/f'seed-{seed}',key+'-'+i)
    out.mkdir(exist_ok=True)
    from concurrent.futures import ThreadPoolExecutor
    import queue,threading
    jobs=load(here/'films148.json')
    assert len(jobs)==len(set(jobs))==25
    assert os.environ['CUDA_VISIBLE_DEVICES']=='5,6'
    todo=queue.Queue()
    if not (here/'fresh-48-871-141.npz').exists():todo.put(('48-871',3))
    lock=threading.Lock()
    def ready(key,i):
        stub=out/f'{key}-{i}'
        return stub.with_suffix('.json').is_file() and stub.with_suffix('.rgb').is_file()
    group=sys.argv[1]
    parts=load(here/'pairs148.json') if group in ('focus','rescues') else []
    if parts:
        assert jobs==[a['id'] for a in parts]
        if group=='focus':jobs=[v for v in jobs if v.startswith(('48-','50-'))]
        lengths={a['id']:a['n'] for a in parts}
    shots=[]
    for k,key in enumerate(jobs):
        if not parts and k==4 and (here/'take148.json').is_file():
            for label in load(here/'take148.json'):
                if not (here/'cameras'/(label+'.npz')).is_file():todo.put((label,2))
        if (here/('clean-'+key+'.json')).is_file():continue
        if all(ready(key,i)for i in (0,1)):encode(key);continue
        for i in (0,1):
            if not ready(key,i):shots.append((key,i))
    if parts:
        shots.sort(key=lambda pair:-lengths[pair[0]][pair[1]])
    for shot in shots:todo.put(shot)
    def lane(index):
        card=5+index%2
        env=environment(card)
        env.update(SIM_TWIN_TASK='put_object_cabinet',NUMBA_NUM_THREADS='1',RAYON_NUM_THREADS='1')
        env['PYTHONPATH']+=':'+str(B/'ops')+':'+str(g/'eval143')
        assert load(Path(env['RLINF_OPENDW_GPU_SCOPE_MANIFEST']))['physical_gpu']==card
        if sys.argv[1]=='check':return
        while True:
            try:key,i=todo.get_nowait()
            except queue.Empty:return
            stem=f'{key}-{i}'
            start=time.monotonic()
            with (out/(stem+'.log')).open('wb') as logf:
                what='capture'if i==2 else 'worker'
                proc=subprocess.run([AP,'-Bu',__file__,what,key,str(i)],cwd=B/'rpent',env=env,stdout=logf,stderr=subprocess.STDOUT)
            print(stem,card,proc.returncode,round(time.monotonic()-start,1),flush=True)
            if i in (2,3):continue
            if proc.returncode:
                print((out/(stem+'.log')).read_text(errors='replace')[-1100:]);raise RuntimeError(stem)
            with lock:
                if all(ready(key,j)for j in (0,1)):encode(key)
    with ThreadPoolExecutor(max_workers=8)as pool:list(pool.map(lane,range(8)))
    if sys.argv[1]!='check':assert all((here/('clean-'+k+'.json')).exists()for k in jobs)
if __name__=='__main__':main()
