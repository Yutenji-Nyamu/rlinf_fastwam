"""One 160-step GAR client. A claim = one frozen scene, all requested styles, fresh state per style."""
from world182 import *
import hashlib,traceback,fcntl,resource,contextlib,signal
G=M.parent;B=G.parents[2];E=G/'eval182ext'
sys.path[:0]=list(map(str,(E,G/'native141',A,M,B/'ops')))
from record182 import camera_frame,CAM,RENDER
from screen181 import snap
from size_official_cohort import digest
from bind174 import contract
from react_eval142 import plan_of
from types import SimpleNamespace
now=time.monotonic
def encode(x):
    return x.tolist() if hasattr(x,'tolist')else str(x)
def clean(x):
    return json.loads(json.dumps(x,default=encode,allow_nan=False))
def scene(t,seed,row,bank):
    from robots.robotwin.collection_rendering import configure_collection_cameras
    from robotwin.envs import vector_env as vector
    ep=make(t,seed,row['episode_info'])
    task=ep.task
    if not RENDER:RENDER.append(task.renderer)
    assert configure_collection_cameras(task.cameras)['spp']==32 and not task.crazy_random_light
    ep.env.set_task_language(row['text'])
    ep.params=row['episode_info'];ep.step=0;ep.seed=seed
    ep.limit=int(vector.load_task_config('_eval_step_limit')[tasks[t]])
    assert task.step_lim==ep.limit and all(row['expert'].values())
    assert ep.env._episode_status(ep.sub)['actual_seed']==seed
    assert ep.task.get_info()==ep.params
    if t==0:
        xy=[task.object.get_pose().p,task.cabinet.get_functional_point(0)[:3]]
        assert np.allclose(xy,row['initial_xyz'],rtol=0,atol=.002)
    else:
        layout=snap(task)
        assert [x[0] for x in layout]==[x[0] for x in row['layout']]
        for a,b in zip(layout,row['layout']):
            if b[0]in ('left_camera','right_camera')and not any(b[1:]):continue
            assert np.allclose(a[1:],b[1:],atol=.002,rtol=0),(a,b)
    return ep
def trace(ep):
    s=state(ep)
    joints=np.concatenate([s[k]for k in ('qpos_target14','arm_qpos_real12','left_tcp_pose','right_tcp_pose')])
    if ep.t==0:w=[ep.task.object.get_pose().p,ep.task.cabinet.get_functional_point(0)[:3]]
    else:w=[getattr(ep.task,k).get_pose().p for k in objects[ep.t]]
    return joints,np.stack(w)
def pack(ep,images,text):
    from robots.robotwin.pi05 import policy_input
    views={k:{'rgb':images[i]} for i,k in enumerate(('head','left_wrist','right_wrist'))}
    return policy_input(dict(views=views,robot_state=state(ep),task_language=text))
class Tracer:
    def __init__(self,client):self.client=client
    def reset(self):
        self.elapsed=0.;self.calls=[];self.raw=[]
    def predict(self,packed):
        req=packed['_collection_request']
        tic=now();r=self.client.predict(packed);wall=now()-tic;self.elapsed+=wall
        q=np.asarray(r['action'])
        assert r['request']==req and q.shape==(160,14)and np.isfinite(q).all()
        self.calls.append(clean(dict(request=req,batch=r['batch_id'],size=r['batch_size'],seconds=wall,audit=r.get('gar_audit'))))
        self.raw.append(q.copy())
        return r
def choose(ep,link,given,req,packed,result,actions):
    original=link.check(ep,given,actions,True)
    choice=(req,result,actions);repeat=None;accepted=False
    if original['goals']:
        new=dict(req,gar=dict(plan_of('repair',original['goals']),channel=req['gar']['channel']))
        packed['_collection_request']=new
        r=ep.policy.predict(packed)
        z=np.asarray(r['action'])
        repeat=link.check(ep,given,z,False)
        if repeat['success']or repeat['quality']>original['quality']+.001:
            choice=(new,r,z);accepted=True
        packed['_collection_request']=choice[0]
    with (ep.out/'reaction.jsonl').open('a')as f:
        print(json.dumps(dict(start=ep.step,call=req['call'],first=original,second=repeat,accepted=accepted),allow_nan=False),file=f)
    return (*choice,accepted)
def execute(ep,channel,link,display,path,row,bank,client,reset,job):
    from verify148 import Controller
    ep.policy=client;ep.out=path
    client.reset()
    task=ep.task
    path.mkdir(exist_ok=True,parents=True)
    (path/'reaction.jsonl').write_text('')
    ctrl=None
    if not ep.t:ctrl=Controller(ep);ctrl.channel=channel
    keep=link is True
    if keep:
        from branch182 import Branch
        task_id,seed_id=ep.t,ep.seed
        link=Branch(ep,lambda:scene(task_id,seed_id,row,bank),trace)
    calls=[];proposals=[];given=[];tracks=[trace(ep)]
    frames=[];intr=[];extr=[]
    tic=now();pixels=simulate=checks=0.
    try:
        while True:
            tick=now()
            view,img=camera_frame(task,display,True)
            frames.append(img)
            intr.append([view[k]['intrinsic_cv']for k in CAM])
            extr.append([view[k]['extrinsic_cv']for k in CAM])
            pixels+=now()-tick
            if task.eval_success or ep.step>=ep.limit:break
            packed=pack(ep,img,row['text'])
            start=ep.step;call=len(calls)+1;name=tasks[ep.t];seed=ep.seed
            noise=int.from_bytes(hashlib.sha256(f"{name}:{seed}:{call}".encode()).digest()[:8],"big")%(2**63-1)
            gar=ctrl.plan(None,4)if ctrl else dict(plan_of('proposal'),channel=channel)
            req=dict(task=name,seed=seed,call=call,noise_seed=noise,gar=gar)
            packed['_collection_request']=req
            before=len(client.raw)
            r=client.predict(packed);act=np.asarray(r['action'])
            tick=now();net=client.elapsed
            if ctrl:choose_req,r,act=ctrl.consider(req,packed,r,act)
            else:choose_req,r,act,accept=choose(ep,link,given,req,packed,r,act)
            if keep:
                ep,part=link.take(accept)
                task=ep.task
                given.extend(act[:len(part)]);tracks.extend(part)
                assert ep.step==start+len(part)
            checks+=now()-tick-(client.elapsed-net)
            proposals.append(act)
            if not keep:
                tick=now()
                with patch.object(task,'_update_render',lambda:None):
                    for a in act:
                        task.take_action(np.array(a,dtype=np.float64),action_type='qpos')
                        if ctrl:ctrl.record(None,a,None)
                        ep.step+=1;given.append(a);tracks.append(trace(ep))
                        assert ep.step==task.take_action_cnt
                        if task.eval_success or ep.step>=ep.limit or (ctrl and ctrl.stop(ep.step)):break
                simulate+=now()-tick
            calls.append(dict(start=start,end=ep.step,decision=clean(choose_req),raw=[before,len(client.raw)]))
        wall=now()-tic
        success=bool(task.eval_success)
        state_array,points=zip(*tracks)
        z=dict(images=frames,states=state_array,world=points,commands=given,proposal=proposals,raw=client.raw,intrinsic=intr,extrinsic=extr)
        np.savez_compressed(path/'tape.npz',**z)
        errors=0
        for line in (path/'reaction.jsonl').read_text().splitlines():
            decision=json.loads(line).get('decision',{})
            # preview_error is the physical reset discrepancy, usually exactly 0.
            errors+=int(decision.get('reason')in ('preview_error','proposal_timeout') or
                        bool(decision.get('error')) or abs(float(decision.get('preview_error') or 0))>1e-5)
        if errors:raise RuntimeError('CPU proposal did not validate')
        key=lambda v:hashlib.sha256(np.asarray(v).tobytes()).hexdigest()
        result=dict(seed=ep.seed,task=tasks[ep.t],channel=channel,steps=ep.step,success=success,limit=ep.limit,
               scenes=bank['sha256'],checkpoint=job['revision'],text=row['text'],calls=calls,events=client.calls,host=os.environ['CUDA_VISIBLE_DEVICES'],
               complete=time.time(),reset_s=reset,pixels_s=pixels,policy_s=client.elapsed,preview_s=checks,execution_s=simulate,wall=wall+reset,
               errors=errors,hashes={k:key(v)for k,v in z.items()})
        if keep:result['carried']=dict(accepted=link.used,replayed=link.replayed)
        write(path/'result.json',result)
        print('end',ep.t,ep.seed,channel,success,ep.step,len(client.raw),round(reset,2),round(wall,2),flush=True)
    finally:
        if ctrl:ctrl.close()
        if keep:link.close()
def main(queue,lane=None):
    from robots.robotwin.pi05 import Pi05VLAClient
    from rpent.utils.rpc.http_rpc import HttpRpcClient
    from size_solver_cache import enable
    from robotwin.envs import vector_env as vector
    from preview182 import Link
    enable();contract()
    card=int(os.environ['CUDA_VISIBLE_DEVICES'])
    gpu=read(Path(os.environ['RLINF_OPENDW_GPU_SCOPE_MANIFEST']))
    assert card in (5,6)and gpu['physical_gpu']==card and gpu['marker_path']==os.environ['LD_PRELOAD']
    job=read(queue/'work.json');t=job['task']
    clients=[]
    if 'routes' not in job:
        job['routes']=[dict(ordinal=0,out=job['out'],revision=job['revision'],offset=0)]
        job['jobs']=[[s,[[0,ch]for ch in chs]] for s,chs in job['jobs']]
    for route in job['routes']:
        client=Pi05VLAClient(HttpRpcClient('http://127.0.0.1:'+str(58200+card+route['offset'])))
        client.validate_contract()
        clients.append(Tracer(client))
    os.environ['SIM_TWIN_TASK']=tasks[t]
    bank=read(D/'tasks'/tasks[t]/'bank.json')
    assert len(bank['seeds'])==192 and bank['sha256']==digest(bank['by_seed'])
    assert hashlib.sha256(Path(vector.__file__).read_bytes()).hexdigest()==bank['runtime_sources']['vector_env']
    proof=A/'branch-pass.json'
    use=bool(t and 'scores' in queue.parts and proof.is_file() and t in read(proof)['allow'])
    link=True if use else Link(t) if t else None
    try:
        fixed=bool(job.get('prime'))
        while not(queue/'stop').exists() and not(A/'hold.eval').exists():
            if fixed:
                ix=lane
                if ix is None or ix>=len(job['jobs']):break
                lane=None
            else:
                with (queue/'next').open('r+')as f:
                    fcntl.flock(f,fcntl.LOCK_EX)
                    ix=int(f.read())
                    if ix>=len(job['jobs']):break
                    f.seek(0);f.write(str(ix+1));f.truncate();f.flush()
            seed,channels=job['jobs'][ix]
            row=bank['by_seed'][str(seed)];context=None
            try:
                for index,ch in channels:
                    route=job['routes'][index]
                    folder=Path(route['out'])/str(t)/str(ch)/str(seed)
                    if (folder/'result.json').exists():continue
                    print('start',ix,t,seed,ch,time.time(),flush=True)
                    begin=now();ep=scene(t,seed,row,bank);reset=now()-begin
                    if context is None:context=ep
                    try:execute(ep,ch,link,context.task,folder,row,bank,clients[index],reset,route)
                    finally:
                        if ep is not context:close(ep)
                        del ep
                    if (queue/'stop').exists()or(A/'hold.eval').exists():return
            finally:
                if context is not None:close(context)
                del context;gc.collect()
    finally:
        if link is True:pass
        elif link:link.close()
        elif sys.argv[1:2]!=['serve']:
            from reactive142 import shutdown
            shutdown()
def serve(key):
    # Drawer controllers send reset=True for each new episode. Reuse only the CPU process.
    try:serve_loop(key)
    finally:
        if 'reactive142' in sys.modules:sys.modules['reactive142'].shutdown()
def serve_loop(key):
    card,index=map(int,key.split('-'))
    assert int(os.environ['CUDA_VISIBLE_DEVICES'])==card
    for line in sys.stdin:
        folder=Path(line.strip())
        assert G/'handoff182'in folder.resolve().parents and folder.name.startswith('clients-')
        with (folder/(key+'.log')).open('ab')as f:
            os.dup2(f.fileno(),1);os.dup2(f.fileno(),2)
        from vulkan182 import init_sapien
        init_sapien(folder)
        # Only the device and renderer survive. Re-read the task, camera and route every time.
        if key=='5-0' and 'task-probe' in folder.parts:
            import cProfile
            cp=cProfile.Profile()
            try:cp.runcall(main,folder,2*index+card-5)
            finally:cp.dump_stats(str(folder/'sample.pstats'))
        else:main(folder,2*index+card-5)
        sys.stdout.flush();sys.stderr.flush()
        (folder/(key+'.done')).touch()
if __name__=='__main__':
    lo,hi=resource.getrlimit(resource.RLIMIT_NOFILE)
    if lo<8192:resource.setrlimit(resource.RLIMIT_NOFILE,(min(hi,8192)if hi>0 else 8192,hi))
    resource.setrlimit(resource.RLIMIT_CORE,(0,resource.getrlimit(resource.RLIMIT_CORE)[1]))
    try:
        if sys.argv[1]=='serve':serve(sys.argv[2])
        else:main(Path(sys.argv[1]))
        sys.stdout.flush();os._exit(0)
    except BaseException:traceback.print_exc();sys.stderr.flush();os._exit(1)
