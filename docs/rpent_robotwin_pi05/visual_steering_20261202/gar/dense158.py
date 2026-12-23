"""Exclusive camera pass at the 80k handoff. The trainer is not running in this stage."""
from plan158 import D,F,M,G,B,commands,digest,read,write,sample
from pathlib import Path
import hashlib,json,time,sys,traceback,os,resource,shutil,subprocess
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict

def scene(rows):
    sys.path.insert(0,str(G/'native141'))
    import capture152
    from size_eval_episode import make_env,points,_camera_meta
    from robots.robotwin.recovery_capture import capture_before
    from size_screened_reset import setup_context
    from size_solver_cache import enable
    from group141 import renderer
    from robotwin.envs import vector_env
    from unittest.mock import patch
    enable()
    book=read(B/'public/cabinet-train-origin192-v1.json')
    train=read(M/'match152.json')
    paired={r['seed']:r['episode'] for r in read(D/'plan.json')if r['style']=='fast'}
    wrap=renderer()
    first=None;ref=None;held=[]
    for r in rows:
        dest=D/r['key']
        if (dest/'pass.json').exists():continue
        dest.mkdir(exist_ok=True)
        cmds=commands(r);n=r['n'];s=r['seed'];entry=book['by_seed'][str(s)]
        assert hashlib.sha256(cmds.tobytes()).hexdigest()==r['control']
        # The public evaluation wording may differ from the matched demonstration.
        wording=entry['text'] if r.get('stage')=='retreat'else train[str(paired[s])]['text']
        assert wording==r['text']
        start=time.time()
        with patch.object(vector_env,'class_decorator',wrap(vector_env.class_decorator,dict(construction={},observations=[]),first)),setup_context(book,s,True):
            env=make_env('put_object_cabinet','demo_clean',s,os.environ['ROBOTWIN_ASSETS_PATH'],700)
            env.reset(env_idx=[0],env_seeds=[s])
        sub=env._sub_env(0);task=sub.task
        assert task.get_info()==entry['episode_info'] and env._episode_status(sub)['actual_seed']==s
        env.set_task_language(entry['text'])
        cam=_camera_meta(env._get_camera(sub,'head'))
        q=[env._robot_state(sub)['qpos_target14'].copy()]
        phys=[]
        rgb=np.lib.format.open_memmap(dest/'rgb.part',mode='w+',dtype='u1',shape=(n,3,240,320,3))
        if first is None:first=task
        held.append(env)
        ready=time.time()
        for i,cmd in enumerate(cmds):
            assert not task.eval_success and task.take_action_cnt==i,(i,n)
            frame=capture_before(env,sub,cam)
            assert np.array_equal(frame['qpos_target14'],q[-1]) or np.allclose(frame['qpos_target14'],q[-1],atol=1e-6)
            for k,v in enumerate(('head','left_wrist','right_wrist')):rgb[i,k]=frame[v]
            if i==0:
                if ref is None:ref=rgb[0].copy()
                assert np.array_equal(ref,rgb[0])
                print('first',r['key'],time.time()-start,flush=True)
            task.take_action(cmd.copy(),action_type='qpos')
            st=env._robot_state(sub)
            q.append(st['qpos_target14'].copy())
            phys.append(np.r_[points(task).ravel(),st['left_tcp_pose'][:3],st['right_tcp_pose'][:3]])
            if (i+1)%50==0:print(r['key'],i+1,round(time.time()-start,2),flush=True)
        assert task.eval_success and task.take_action_cnt==n
        for _ in range(200):task.scene.step()
        assert task.check_success()
        q=np.asarray(q,dtype='f');phys=np.array(phys)
        assert q.shape==(n+1,14)and phys.shape==(n,12)and np.isfinite(phys).all()and np.isfinite(q).all()
        assert (np.ptp(rgb,axis=(2,3,4))>0).all()
        assert np.array_equal(q,np.load(D/'state'/(r['key']+'.npy')))
        if r['style']=='follow':
            with np.load(F/(r['group']+'.npz'))as z:
                t=r['anchor'];assert np.array_equal(z['state'],q[t])
                same=bool(np.array_equal(rgb[t],z['rgb']))
                if r['branch']==.5:
                    assert np.array_equal(np.load(M/'interval157'/(r['group']+'-0.5.npy')),q)
                else:
                    target=z['actions'][int(r['branch'])]
                    assert np.array_equal(q[t+1:t+1+len(target)],target)
        else:
            with np.load(M/'frames155'/(r['key']+'.npz'))as z:
                old=json.loads(str(z['meta']))
                assert np.array_equal(q,z['q'])and np.max(abs(phys-z['physical']))<1.e-5
                same=bool(np.array_equal(rgb[old['starts']],z['rgb']))
        rgb.flush();del rgb
        (dest/'rgb.part').replace(dest/'rgb.npy')
        np.save(dest/'q.npy',q)
        np.savez(dest/'execution.npz',commands=cmds,physical=phys)
        report=dict(seed=s,n=n,success=True,settled=True,control=r['control'],old_pixels=same,
                    setup=round(ready-start,3),seconds=round(time.time()-start,3),
                    sha={x:digest(dest/x)for x in ['rgb.npy','q.npy','execution.npz']})
        write(dest/'pass.json',report)
        print('done',r['key'],n,same,report['seconds'],flush=True)

if __name__=='__main__' and sys.argv[1]=='shoot':
    try:scene(json.loads(sys.argv[2]));os._exit(0)
    except BaseException:traceback.print_exc();os._exit(1)

def launch(card,rows):
    import capture152 as src
    env=src.environment(card)
    env.update(SIM_TWIN_TASK='put_object_cabinet',NUMBA_NUM_THREADS='1',RAYON_NUM_THREADS='1')
    env['PYTHONPATH']+=':'+str(B/'ops')+':'+str(G/'eval143')
    assert read(Path(env['RLINF_OPENDW_GPU_SCOPE_MANIFEST']))['physical_gpu']==card
    log=D/(rows[0]['key']+'.log')
    with log.open('ab')as h:
        p=subprocess.run([src.AP,'-Bu',__file__,'shoot',json.dumps(rows)],cwd=B/'rpent',env=env,stdout=h,stderr=subprocess.STDOUT,timeout=1800)
    print(time.strftime('%T'),card,rows[0]['key'],len(rows),p.returncode,flush=True)
    if p.returncode:raise RuntimeError(log.read_text()[-1200:])

def render_all():
    from run152 import JOBS
    assert read(JOBS/'gar154-one/retention118.json')['latest']==80000
    assert read(G.parents[1]/'queue.json')['stage']=='gar152_eval154'
    q=sample()
    assert max(q[2][0],q[3][0])<3600
    lo,hi=resource.getrlimit(resource.RLIMIT_NOFILE)
    if lo<8192:resource.setrlimit(resource.RLIMIT_NOFILE,(min(8192,hi),hi))
    rows=read(D/'plan.json')
    todo=[r for r in rows if not (D/r['key']/'pass.json').exists()]
    assert shutil.disk_usage(D).free>sum(r['n']*691200 for r in todo)+28*2**30
    # One camera process owns one seed. Reuse the first native display across fresh worlds.
    grouped=defaultdict(list)
    for r in todo:grouped[r['seed']].append(r)
    chunks=[]
    for group in grouped.values():
        for i in range(0,len(group),4):chunks.append(group[i:i+4])
    lanes=[[]for _ in range(24)]
    load=[0]*len(lanes)
    for part in sorted(chunks,key=lambda xs:-sum(r['n']for r in xs)):
        j=int(np.argmin(load))
        lanes[j].append(part)
        load[j]+=sum(r['n']for r in part)
    def worker(i):
        for batch in lanes[i]:
            if (D/'pause').exists():return
            try:launch(5+i%2,batch)
            except Exception:traceback.print_exc()
    print('capture',time.strftime('%T'),q,len(todo),len(chunks),load,flush=True)
    # Exercise both storage types through a single native pilot before scaling out.
    if len(todo)==370:
        for key in ['0-fast','281-carry-1']:
            launch(5 if key=='0-fast' else 6,[next(r for r in todo if r['key']==key)])
    with ThreadPoolExecutor(24)as pool:list(pool.map(worker,range(24)))
    left=[r for r in rows if not (D/r['key']/'pass.json').exists()]
    if left and len(left)<=24 and not (D/'pause').exists():
        def retry(a):
            j,r=a
            try:launch(5+j%2,[r])
            except Exception:traceback.print_exc()
        with ThreadPoolExecutor(6)as pool:list(pool.map(retry,enumerate(left)))
    tally=defaultdict(int)
    for r in rows:
        d=D/r['key']
        rec=read(d/'pass.json')
        assert rec['success']and rec['settled']and rec['control']==r['control']and rec['n']==r['n']
        assert np.load(d/'rgb.npy',mmap_mode='r').shape==(r['n'],3,240,320,3)
        tally[r['style']]+=1
        tally['ticks']+=r['n']
        tally['old_pixel_matches']+=rec['old_pixels']
    # Every route entering at the same state must receive the exact same image.
    matched=0
    for group in {r.get('group')for r in rows} - {None}:
        a=[r for r in rows if r.get('group')==group]
        ref=None
        for r in a:
            x=np.load(D/r['key']/'rgb.npy',mmap_mode='r')[:r['common']+1]
            if ref is not None:assert np.array_equal(ref,x),r['key']
            else:ref=x
        matched+=1
    assert matched==93
    write(D/'capture.json',dict(time=time.time(),paired=matched,rows=tally))
    print('ready',dict(tally),flush=True)
if __name__=='__main__' and sys.argv[1]=='exclusive':render_all()
