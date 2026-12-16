"""RoboTwin GRPO: replay the full vector_env step contract with real stored native RGB or a live service."""
import json, os, time, sys, multiprocessing
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from hashlib import sha256
from sim_cpu79 import save
from sim_fan79 import NAMES,install,Client,BANK,Archive,setup,B,EVALUATION


class Tape(Archive):
    def __init__(self,source,case,member):
        super().__init__(case)
        self.batches=[np.load(source/f'view{member}-{i}.npy') for i in range(4)]
        self.n=0
    def render(self,bodies,poses):
        # Only two distinct RGB requests, at step zero and at the end of the H50.
        selected=self.batches[0] if self.n==0 else self.batches[-1]
        self.n+=1
        m=self.meta
        return dict(zip(NAMES,selected,strict=True)),{'left_camera':{},'right_camera':{},
            'head_camera':dict(intrinsic_cv=m['intrinsic_K'],extrinsic_cv=m['extrinsic_cv'],cam2world_gl=m['cam2world_gl'])}


def signature(digest,value):
    a=np.ascontiguousarray(value)
    assert not a.dtype.hasobject
    digest.update(str((a.shape,a.dtype.str)).encode())
    digest.update(a.tobytes())


def run_one(out,root,scope,address,group,member,gate):
    from size_eval_episode import Episode,points
    import size_eval_episode as runner
    from sim_trial_twin import instrument
    from cabinet_slots import handle_position
    from sim_drawer_gate78 import make_check
    part=root/'accel70/tg32'/str(group)
    ref=json.loads((part/'case/lane-0.json').read_bytes())['episodes']
    row=next(x for x in ref if x['member']==member)
    seed=row['seed']
    with np.load(part/'group.npz')as f:action=f['actions'][member]
    assert sha256(action.tobytes()).hexdigest()==row['actions']
    case=EVALUATION/f'cabinet-base-{BANK}/formal/A/seed-{seed}'
    tape=Tape(part/'case',case,member)
    runner.Pi05VLAClient=lambda transport:tape
    scope._client=Client(tape if address=='archive'else scope.RenderClient(address))
    args=SimpleNamespace(output=out,condition='A',seeds=[seed],screened_reset=True,production_sorting=False,
            checkpoint=json.loads((case/'initial.json').read_bytes())['checkpoint'],
            instruction_manifest=B/'public'/f'{BANK}.json',policy_endpoint='http://127.0.0.1:1',
            sam_endpoint=None,refine=False,collect_action_images=False)
    start=time.monotonic()
    ep=Episode(args,seed)
    if gate:ep.task.check_success=make_check(ep.task)
    counts,timers=instrument(ep.task,'TG','setup',False)
    states,pixels,scores=sha256(),sha256(),sha256()

    def state():
        r=ep.env._robot_state(ep.sub)
        for k in ('qpos_target14','left_tcp_pose','right_tcp_pose'):signature(states,r[k])
        for arm in (ep.task.robot.left_entity,ep.task.robot.right_entity):
            signature(states,arm.get_qpos())
            signature(states,arm.get_qvel())
        signature(states,points(ep.task))
        signature(states,handle_position(ep.task))
        signature(states,ep.task.object.get_pose().q)
        signature(scores,[ep.task.take_action_cnt,int(ep.task.eval_success)])

    def frame():
        ob,_=ep.observe()
        for k in ('head','left_wrist','right_wrist'):signature(pixels,ob['views'][k]['rgb'])

    state()
    frame()
    barrier.wait(timeout=240)
    ready=time.monotonic()
    obs=ep.sub.step(action)
    state()
    for k in ('reward','terminated','truncated'):signature(scores,obs[k])
    for k,v in sorted(obs['obs'].items()):
        if isinstance(v,np.ndarray):signature(pixels if v.ndim>=3 else states,v)
    frame()
    end=time.monotonic()
    result=dict(seed=seed,member=member,steps=ep.task.take_action_cnt,success=bool(ep.task.eval_success),
                first_success_tick=counts['first_success_tick'],physics_ticks=counts['physics_ticks'],
                scores=scores.hexdigest(),state=states.hexdigest(),rgb=pixels.hexdigest())
    different=[k for k,v in result.items() if row[k]!=v]
    client=scope._client
    save(out/'step.json',dict(**result,diff=different,skipped=client.skipped,renders=len(client.seconds),
                start=start,ready=ready,end=end,check=counts['score_checks']))
    ep.env.offload(clear_cache=True)
    scope.close_worker_client()


def work(idx,d,s,scope,address,gate):
    with (d/f'cpu-{idx}.log').open('wb')as log:
        os.dup2(log.fileno(),1)
        os.dup2(log.fileno(),2)
        run_one(d/str(idx),s,scope,address,idx//8,idx%8,gate)


def run(d,groups,address,gate):
    t=time.monotonic()
    d.mkdir()
    s=d.parents[1]
    assert (s/'accel70/tg32').is_dir()
    scope=setup(None)
    install(scope)
    assert len(list(Path('/proc/self/task').iterdir()))==1
    mp=multiprocessing.get_context('fork')
    global barrier
    barrier=mp.Barrier(groups*8)
    jobs=[mp.Process(target=work,args=(i,d,s,scope,address,gate))for i in range(8*groups)]
    ready=time.monotonic()
    for j in jobs:j.start()
    for j in jobs:j.join()
    assert all(j.exitcode==0 for j in jobs),[i for i,j in enumerate(jobs)if j.exitcode!=0]
    data=[json.loads((d/str(i)/'step.json').read_bytes())for i in range(len(jobs))]
    report=dict(n=len(jobs),gate=gate,mode='archive'if address=='archive'else 'live',
       startup=ready-t,total=time.monotonic()-t,wall=max(r['end']for r in data)-min(r['start']for r in data),
       resident=max(r['end']for r in data)-min(r['ready']for r in data),
       worker_compute=[round(x['end']-x['ready'],6) for x in data],
       checks=sum(x['check']for x in data),ticks=sum(x['physics_ticks']for x in data),
       renders=sum(r['renders']for r in data),skipped=sum(r['skipped']for r in data),
       mismatch={i:r['diff']for i,r in enumerate(data)if r['diff']})
    print(report)
    save(d/'trial.json',report)


if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],int(sys.argv[4]))
