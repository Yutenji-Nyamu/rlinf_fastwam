"""Isolated A/B on real 5/6 GPU slots. Never writes in the formal evaluation tree."""
import json, os, sys, time, signal, tempfile, subprocess, resource
from pathlib import Path
from contextlib import ExitStack
from size_runtime import B, EVALUATION, AP, environment, setting
import size_experiment_queue as q

OPS=B/'ops'
ROOT=B/'size-ranking-1207/sim-261214/accel79'
JOBS=B.parents[1]/'models/cabinet-clean-192'
BANK='-cabinet-train-origin192-v1'


def gpu_env(card):
    env=environment(card)
    env['PYTHONPATH']+=os.pathsep+str(ROOT)+os.pathsep+str(OPS)
    scope=json.loads(Path(env['RLINF_OPENDW_GPU_SCOPE_MANIFEST']).read_bytes())
    assert card in (5,6) and card==int(scope['physical_gpu'])==int(env['CUDA_VISIBLE_DEVICES'])
    assert scope['marker_path']==env['LD_PRELOAD']
    return env


def cpu_env():
    env={**os.environ,**q.read(B/'inference-environment.json')}
    env.pop('LD_PRELOAD',None)
    env.update(CUDA_VISIBLE_DEVICES='',NVIDIA_VISIBLE_DEVICES='none',VK_ICD_FILENAMES='/dev/null',VK_DRIVER_FILES='/dev/null',
        RPENT_LAZY_CUROBO='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMBA_NUM_THREADS='1',
        RAYON_NUM_THREADS='1',PYTHONPATH=':'.join(map(str,[ROOT,B/'rpent',OPS,B/'inference',B/'training'])))
    return env


def sharing(scope):
    """TG only. Share immutable display geometry by its exact event digest.

    The first frame additionally requires byte-identical body and camera poses.
    Other observations use a fresh native draw, even within the same group.
    """
    make=scope.EpisodeScene
    scenes,first={},{}
    class Group:
        def __init__(self,spec,realizer):
            self.key=spec['digest']
            if self.key not in scenes:scenes[self.key]=make(spec,realizer)
            self.canvas=scenes[self.key]
            self.camera_names=self.canvas.camera_names
            self.image_shape=self.canvas.image_shape
            self.begin=True

        def render(self,body,cameras):
            if self.begin:
                self.begin=False
                key=(self.key,body.tobytes(),cameras.tobytes())
                if key not in first:
                    rgb,info=self.canvas.render(body,cameras)
                    first[key]=({k:v.copy()for k,v in rgb.items()},info)
                return first[key]
            return self.canvas.render(body,cameras)

        def close(self):
            self.canvas=None
    scope.EpisodeScene=Group
    return scenes,first


def render(address,parent,mode='fresh'):
    from sim_image79 import device,roboscope
    device()
    scope=roboscope()
    def halt(*args):
        signal.signal(signal.SIGTERM,signal.SIG_IGN)
        sys.exit(0)
    signal.signal(signal.SIGTERM,halt)
    if mode=='tg':scenes,first=sharing(scope)
    try:
        scope.serve(address,int(parent))
    finally:
        if mode=='tg':
            print('unique scenes and first inputs',len(scenes),len(first),flush=True)
            for item in scenes.values():item.close()


def child(stack,cmd,store,env):
    log=stack.enter_context(store.open('xb'))
    proc=subprocess.Popen(cmd,cwd=B/'rpent',env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
    stack.callback(q.stop_process,proc)
    return proc


def compare(out,base,seeds):
    import numpy as np
    result=[]
    for seed in seeds:
        a,b=[p/f'seed-{seed}'for p in (out,base)]
        cuts=lambda d:[(x['start'],x['end'],x.get('route'),x['noise_seed'],x['instruction'])for x in map(json.loads,(d/'chunks.jsonl').read_bytes().splitlines())]
        x,y=cuts(a),cuts(b)
        shots=matches=commands=0
        worst=0.
        l1=[]
        for one,two in zip(x,y):
            if one[0]!=two[0]:break
            with np.load(a/f'input-{one[0]:04d}.npz')as f,np.load(b/f'input-{two[0]:04d}.npz')as g:
                for k in ('model_head','wrists'):
                    e=np.abs(f[k].astype(np.int16)-g[k])
                    n=1 if k=='model_head'else 2
                    l1.extend(e.reshape(n,-1).mean(1).tolist())
                    matches+=int((e.reshape(n,-1).max(1)==0).sum())
                    shots+=n
                commands+=int(np.array_equal(f['actions'],g['actions']))
                worst=max(worst,float(abs(f['actions']-g['actions']).max()))
        with np.load(a/'scorer.npz')as f,np.load(b/'scorer.npz')as g:
            trace=bool(np.array_equal(f['step_xyz_tcp_grip_qpos'],g['step_xyz_tcp_grip_qpos']))
        row=dict(seed=seed,same_chunks=x==y,calls=len(x),shots=shots,identical=matches,mae=float(np.mean(l1)),
                 actions=commands,action_abs_max=worst,same_states=trace,
                 won=q.read(a/'result.json')['native_success'],ref_won=q.read(b/'result.json')['native_success'])
        result.append(row)
    return result


def run(dest,card,kind,tag,seeds,*,bank=None):
    assert kind in ('native','central') and card in (5,6)
    if bank is None:
        assert tag in ('fixed73-recenter-30000','fixed73-regrasp-35000','fixed73-recenter-44500',
                     'fixed73-regrasp-46500','cabinet-placement75-route-only-44500')
    else:
        # A prospective trial reads the new bank but never the target evaluation.
        import re
        assert kind=='native' and re.fullmatch(r'cabinet-(?:placement75|retry75|prevent75)-(?:final|best|early)-[0-9]+',tag)
        assert bank.resolve()==Path(dest).parent.resolve()/tag and ROOT in bank.resolve().parents
    assert seeds and len(seeds)==len(set(seeds)) and set(seeds)<=set(q.read(B/'public/cabinet-train-origin192-v1.json')['seeds'])
    model=JOBS/tag if bank is None else bank
    assert (model/'size_slots.json').is_file()
    name=(tag if tag.startswith('cabinet-')else 'cabinet-'+tag)+BANK
    base=EVALUATION/name/'formal/A'
    root=Path(dest)
    root.mkdir(parents=True)
    folder=root/name/'formal/A'
    if kind=='native':folder.mkdir(parents=True)
    port=53700+card
    start=time.monotonic()
    soft,hard=resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE,(min(max(soft,8192),hard),hard))
    with ExitStack()as stack:
        if kind=='central':
            temp=stack.enter_context(tempfile.TemporaryDirectory(dir=root,prefix='rs-'))
            address=str(Path(temp)/'r')
            if len(address.encode())>=107:
                temp=stack.enter_context(tempfile.TemporaryDirectory(prefix='rs79-'))
                address=str(Path(temp)/'r')
            server=child(stack,[AP,'-Bu',__file__,'render',address,str(os.getpid())],root/'render.log',gpu_env(card))
        svc=q.start_service(stack,[sys.executable,str(OPS/'cabinet_policy73.py'),str(card),'policy','normal',
            '--model-path',str(model),'--rlinf-repo',setting('--pi05-rlinf-repo'),'--port',str(port),'--max-batch','16',
            '--metrics',str(root/'batches.jsonl')],port,root/'policy.log')
        q.wait_services([svc])
        ready=time.monotonic()
        if kind=='central':
            while not Path(address).exists():
                if server.poll() is not None or time.monotonic()-ready>120:raise RuntimeError('RoboScope did not start')
                time.sleep(.25)
            proc=child(stack,[AP,'-Bu',OPS/'sim_fan79.py',str(folder),tag,address,f'http://127.0.0.1:{port}',
                             str(len(seeds)),*map(str,seeds)],root/'worker.log',cpu_env())
            if proc.wait()!=0:raise RuntimeError('see worker.log and cpu logs')
            assert server.poll()is None
        else:
            trial=q.wave(card,'A',seeds,folder,model,port,None)
            assert set(trial['completed'])==set(seeds) and not trial['invalid'] and not trial['stalled'] and trial['code']==0
        done=time.monotonic()
    reference=compare(folder,base,seeds) if bank is None else []
    widths=[r['numerical_width']for line in (root/'batches.jsonl').read_bytes().splitlines()for r in json.loads(line)['requests']]
    assert set(widths)=={16}
    elapsed=time.monotonic()-start
    record=dict(tag=tag,kind=kind,card=card,seeds=seeds,numerical_width=16,calls=len(widths),
                load_s=ready-start,main_s=done-ready,total_s=done-start,including_audit_s=elapsed,
                paired=reference)
    q.save(root/'live.json',record)
    print(tag,kind,len(seeds),done-start,len(widths),sum(x['same_states'] for x in reference),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='tg':
        dest,card,groups=sys.argv[2:]
        card=int(card)
        assert int(groups)in (1,2,4)and card in (5,6)
        root=Path(dest)
        with ExitStack()as stack:
            temp=stack.enter_context(tempfile.TemporaryDirectory(prefix='tg79-'))
            address=str(Path(temp)/'r')
            srv=child(stack,[AP,'-Bu',__file__,'render',address,str(os.getpid()),'tg'],root.with_suffix('.render.log'),gpu_env(card))
            until=time.monotonic()+120
            while not Path(address).exists():
                if srv.poll() is not None or time.monotonic()>until:raise RuntimeError('TG renderer failed')
                time.sleep(.1)
            proc=child(stack,[AP,'-Bu',OPS/'sim_tg79.py',str(root),groups,address,'1'],root.with_suffix('.worker.log'),cpu_env())
            if proc.wait()!=0:raise RuntimeError('see TG worker logs')
            print(q.read(root/'trial.json'))
    elif sys.argv[1]=='render':
        render(*sys.argv[2:])
    else:
        dest,card,kind,tag,*seeds=sys.argv[1:]
        run(dest,int(card),kind,tag,list(map(int,seeds)))
