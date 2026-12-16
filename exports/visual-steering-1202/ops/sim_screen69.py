"""Compare one versus two native display scenes at unchanged physics, samples and requests."""
import json, time, threading, os, sys
from pathlib import Path
from copy import copy
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from sim_width65 import s,HERE
from sim_trial_twin import BANK,SRC
from types import SimpleNamespace
from time import perf_counter as now
import hashlib

def trial(folder,rank):
    import size_eval_episode as sensor
    from size_solver_cache import enable_if_verified
    enable_if_verified(s.B/"size-ranking-1207/solver-cache-verified.json")
    sensor.Pi05VLAClient.validate_contract=lambda self:None
    seed=s.read(BANK)['seeds'][rank]
    ck=s.read(SRC/f'seed-{seed}'/'initial.json')['checkpoint']
    def make(name):
        args=SimpleNamespace(output=folder/name,condition="A",instruction_manifest=BANK,policy_endpoint="http://127.0.0.1:1",screened_reset=True,checkpoint=ck)
        return sensor.Episode(args,seed)
    t=now()
    displays=[make('d0'),make('d1')]
    built=now()-t
    locks=[threading.Lock(),threading.Lock()]
    eps=[make(str(j)) for j in range(8)]
    from sim_trial_twin import instrument
    actions=np.load(folder/'group.npz')['actions']
    def init(j):
        ep=eps[j]
        instrument(ep.task,'TG','setup')
        # Advance only the original physical robot. The paired photos below replay the exact final poses.
        return ep.sub.step(actions[j])['reward']
    def arms(task):return task.robot.left_entity,task.robot.right_entity,task.cabinet.actor
    def digest(arr):return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()
    def state(task):
        return digest(np.r_[tuple(r.get_qpos() for r in arms(task))+(task.object.get_pose().p,task.object.get_pose().q)])
    barrier=threading.Barrier(8,timeout=120)
    def camera(j):
        ep=eps[j]; task=ep.task
        n=j%2 if mode=='two' else 0
        other=displays[n].task
        before=state(task)
        barrier.wait()
        t0=now()
        with locks[n]:
            t1=now()
            for src,dst in zip(arms(task),arms(other)):dst.set_qpos(src.get_qpos())
            other.cabinet.actor.set_root_pose(task.cabinet.actor.get_root_pose())
            other.object.actor.set_pose(task.object.get_pose())
            other._update_render()
            own,sync=task.cameras,task._update_render
            task.cameras=other.cameras
            if mode!='one':task._update_render=lambda:None
            t2=now()
            try:obs=task.get_obs()['observation']
            finally:task.cameras,task._update_render=own,sync
            t3=now()
        a=np.stack([obs[k]['rgb'] for k in ('head_camera','left_camera','right_camera')])
        assert before==state(task)
        return a,dict(start=t0,lock=t1-t0,pose=t2-t1,photo=t3-t2,end=t3,hash=digest(a),state=before)
    rows=[]
    with ThreadPoolExecutor(8) as pool:
        reward=list(pool.map(init,range(8)))
        for rep,mode in enumerate(['one','two','skip','one','skip','two','two','skip','one']):
            pics,stats=zip(*pool.map(camera,range(8)))
            if rep==0:reference=np.stack(pics)
            mae=np.abs(np.stack(pics).astype('f')-reference).mean(axis=(2,3,4))
            rows.append(dict(rep=rep,mode=mode,wall=max(r['end'] for r in stats)-min(r['start'] for r in stats),
                    mae=mae.tolist(),lanes=stats))
            s.save(folder/'timing.json',dict(build2=built,seed=seed,rows=rows))
    for ep in eps+displays:ep.env.offload(clear_cache=True)
if __name__=='__main__':trial(Path(sys.argv[1]),int(sys.argv[2]))
