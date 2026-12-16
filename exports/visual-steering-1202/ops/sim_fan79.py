"""Isolated drawer benchmark. Original Episode loop + CPU simulation + RoboScope central RGB.

An explicit 'archive' mode substitutes recorded RGB and responses for a wiring test.
Live mode requires an independent renderer socket and the normal fixed-width policy server.
"""
from pathlib import Path
import os, sys, time, json, multiprocessing, hashlib
from types import SimpleNamespace
import numpy as np
from sim_cpu79 import attach, save
from sim_scope79 import setup
from size_runtime import EVALUATION,B

NAMES=('head_camera','left_camera','right_camera')
BANK='cabinet-train-origin192-v1'


class RGB:
    """Serve the calibration metadata expected by RPent from RoboScope's RGB response."""
    def __init__(self,pack,key):
        self.pack,self.key=pack,key
    def info(self):
        p=self.pack
        if p.config is None:
            p.task._update_render()
            p.update_picture()
        return p.config[self.key]
    def get_intrinsic_matrix(self):return self.info()['intrinsic_cv']
    def get_extrinsic_matrix(self):return self.info()['extrinsic_cv']
    def get_model_matrix(self):return self.info()['cam2world_gl']
    def get_width(self):return self.pack.images[self.key].shape[1]
    def get_height(self):return self.pack.images[self.key].shape[0]


class Archive:
    """Return the original stored packets for this seed. Enforce state, route and noise."""
    camera_names=NAMES
    def __init__(self,case):
        self.case=case
        self.meta=json.loads((case/'initial.json').read_bytes())['camera']
        self.steps=list(map(json.loads,(case/'chunks.jsonl').read_bytes().splitlines()))
        self.n=0
    def validate_contract(self):pass
    def reset(self,spec):
        self.spec=spec['digest']
    def render(self,bodies,poses):
        j=self.steps[min(self.n,len(self.steps)-1)]['start']
        with np.load(self.case/f'input-{j:04d}.npz')as batch:
            imgs=dict(zip(NAMES,(batch['head'],*batch['wrists']),strict=True))
        if self.n==len(self.steps):
            from PIL import Image
            imgs['head_camera']=np.asarray(Image.open(self.case/'final.png').convert('RGB'))
        m=self.meta
        # The offline path only consumes the head calibration in condition A.
        return imgs,{'left_camera':{},'right_camera':{},'head_camera':dict(intrinsic_cv=m['intrinsic_K'],extrinsic_cv=m['extrinsic_cv'],cam2world_gl=m['cam2world_gl'])}
    def predict(self,batch):
        entry=self.steps[self.n]
        request=batch['_collection_request']
        assert list(request['prompt_route'])==entry['route'] and request['noise_seed']==entry['noise_seed']
        with np.load(self.case/f"input-{entry['start']:04d}.npz")as z:
            for k,tgt in [('main_images','model_head'),('wrist_images','wrists'),('states','state')]:
                assert np.array_equal(batch[k][0],z[tgt]),(k,entry['start'])
            actions=z['actions'].copy()
        self.n+=1
        return dict(action=actions,request=request,batch_id=self.n)
    def close(self):pass


class Client:
    """The same scene and camera pose request during startup returns the same RGB."""
    def __init__(self,original):
        self.base=original
    def reset(self,spec):
        tic=time.perf_counter()
        self.base.reset(spec)
        self.reset_s=time.perf_counter()-tic
        self.camera_names=self.base.camera_names
        self.last=None
        self.skipped=0
        self.seconds=[]
    def render(self,bodies,cameras):
        tic=time.perf_counter()
        key=self.tick,bodies.tobytes(),cameras.tobytes()
        if self.last!=key:
            self.last=key
            self.rgb=self.base.render(bodies,cameras)
            self.seconds.append(time.perf_counter()-tic)
        else:
            self.skipped+=1
        return self.rgb
    def close(self):self.base.close()


def install(scope):
    remote=scope.RemoteCameras
    class Cameras(remote):
        def update_picture(self):
            self.client.tick=getattr(self.task,'take_action_cnt',0)
            super().update_picture()
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.static_camera_name=['head_camera']
            self.static_camera_list=[RGB(self,'head_camera')]
            self.collect_wrist_camera=True
            self.left_camera=RGB(self,'left_camera')
            self.right_camera=RGB(self,'right_camera')
    scope.RemoteCameras=Cameras


def worker(idx,d,scope,tag,address,endpoint,seeds):
    with (d/f'cpu-{idx}.log').open('wb')as log:
        os.dup2(log.fileno(),1)
        os.dup2(log.fileno(),2)
        from size_eval_episode import Episode
        import size_eval_episode as runner
        from size_solver_cache import enable
        enable()
        live=address!='archive'
        if live:
            client=Client(scope.RenderClient(address))
            scope._client=client
        model=Path('/data/chenyiteng/models/cabinet-clean-192')/tag
        args=SimpleNamespace(output=d,condition='A',seeds=seeds,screened_reset=True,production_sorting=False,
            checkpoint=str(model),instruction_manifest=B/'public'/f'{BANK}.json',policy_endpoint=endpoint,
            sam_endpoint=None,refine=False,collect_action_images=False)
        assert (model/'size_slots.json').is_file()
        for seed in seeds:
            if not live:
                case=EVALUATION/f'cabinet-{tag}-{BANK}/formal/A/seed-{seed}'
                tape=Archive(case)
                client=Client(tape)
                scope._client=client
                runner.Pi05VLAClient=lambda transport:tape
            t=time.perf_counter()
            episode=Episode(args,seed)
            count,_,_,_=attach(episode.task,'both',False)
            s=time.perf_counter()
            episode.run()
            e=time.perf_counter()
            out=episode.out
            result=json.loads((out/'result.json').read_bytes())
            if not live:
                with np.load(out/'scorer.npz')as x,np.load(case/'scorer.npz')as y:
                    assert np.array_equal(x['step_xyz_tcp_grip_qpos'],y['step_xyz_tcp_grip_qpos'])
                assert result['native_success']==json.loads((case/'result.json').read_bytes())['native_success']
                assert tape.n==len(tape.steps)
            rec=dict(seed=seed,start=t,ready=s,end=e,reset=client.reset_s,skipped=client.skipped,
                clocks=client.seconds,ticks=count['ticks'],won=bool(result['native_success']),steps=result['steps'])
            save(out/'performance.json',rec)
            episode.env.offload(clear_cache=True)
        scope.close_worker_client()


def run(d,tag,address,endpoint,seeds,lanes):
    d.mkdir(parents=True)
    start=time.perf_counter()
    scope=setup(None)
    install(scope)
    assert len(list(Path('/proc/self/task').iterdir()))==1
    ctx=multiprocessing.get_context('fork')
    jobs=[ctx.Process(target=worker,args=(i,d,scope,tag,address,endpoint,seeds[i::lanes])) for i in range(lanes)]
    ready=time.perf_counter()
    for p in jobs:p.start()
    for p in jobs:p.join()
    assert all(p.exitcode==0 for p in jobs),[i for i,p in enumerate(jobs)if p.exitcode!=0]
    rows=[json.loads((d/f'seed-{seed}/performance.json').read_bytes())for seed in seeds]
    rec=dict(imports=ready-start,wave=time.perf_counter()-ready,task=tag,workers=lanes,archive=address=='archive',
             n=len(rows),won=sum(x['won']for x in rows),actions=sum(x['steps']for x in rows),ticks=sum(x['ticks']for x in rows),
             renders=sum(len(x['clocks'])for x in rows),skipped=sum(x['skipped']for x in rows))
    print(rec)
    save(d/'trial.json',rec)


if __name__=='__main__':
    d,tag,address,endpoint,lanes,*seeds=sys.argv[1:]
    seeds=list(map(int,seeds))if seeds else json.loads((B/'public'/f'{BANK}.json').read_bytes())['seeds']
    run(Path(d),tag,address,endpoint,seeds,int(lanes))
