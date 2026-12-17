"""Run independent score and motor ablations in the existing Dojo split template.

The worker wrapper binds optional methods only after native scene initialization.
The sampler, physics, rendering, recording, scoring order and gripper rules stay
in the installed implementation. 'prepare' checks arguments without starting Kit.
"""
import hashlib,json,os,sys,time,runpy
from pathlib import Path

OPS=Path(__file__).resolve().parent
SRC=OPS.parent/'size-ranking-1207/sim-261214/accel71/src'


VARIANTS=('reference','shape','motor','shape-motor','motor_static','jaws')


def score_settings(variant, cached):
    """Share the CPU-tested option between archive replay and the native sampler."""
    return ('shape-motor' if variant == 'motor_static' else variant,
            cached or variant in ('jaws','motor_static'))


def bind_jaws(mgr,robot):
    # For this task only, RewardManager.step reads jaws and never advances the sim.
    # Re-read the CPU tensor after each action, keep native float32 mean and threshold.
    run=mgr.step
    def step(*args,**kw):
        orig=robot.get_end_effector_real_val
        views={}
        def get(robot,env_idx_list=None):
            if env_idx_list is None or len(env_idx_list)!=1:
                return orig(robot,env_idx_list)
            arm=robot
            if arm.gripper_joint_indices!=[6,7]:
                return orig(robot,env_idx_list)
            if arm.arm_name not in views:
                key=arms.robot_key[arms.robot_list.index(arm)]
                q=key.data.joint_pos
                if q.device.type!='cpu':
                    return orig(robot,env_idx_list)
                views[arm.arm_name]=q.detach().numpy()[:,6:8]
            i=env_idx_list[0]
            return {i:views[arm.arm_name][i]}
        arms=robot
        robot.get_end_effector_real_val=get
        try:
            return run(*args,**kw)
        finally:
            robot.get_end_effector_real_val=orig
    mgr.step=step


def bind_motor(manager, variant, meta):
    if variant in ('motor','shape-motor'):
        from sim_joint88 import bind as install
        install(manager,meta,'pair')


def bind(manager, variant, read_box, project, rows):
    from sim_bottle80 import short_step
    run=manager.step
    if variant in ('shape','shape-motor','jaws'):
        run=short_step(manager,project,read_box)
    def observed(*args,**kwargs):
        start=time.perf_counter()
        val=run(*args,**kwargs)
        elapsed=time.perf_counter()-start
        rows.append((elapsed,tuple(map(len,manager.check_list)),tuple(manager.score_completed_count)))
        return val
    manager.step=observed
    if variant=='jaws':
        bind_jaws(manager,manager.func_parser.robot_manager)


def worker():
    cfg=json.loads(Path(os.environ['DOJO_GRPO_NATIVE_CONFIG']).read_bytes())
    assert cfg['gpu'] in (5,6) and cfg['device_view']['uuid']==os.environ['DOJO_PRIVATE_GPU_VIEW']
    assert cfg['task']=='put_bottles_into_dustbin'
    variant=os.environ['DOJO_SCORE80']
    assert variant in VARIANTS
    import native_entry
    reset=native_entry.NativeLoop.reset
    step=native_entry.NativeLoop.step
    rows=[]

    def init(self,*args,**kwargs):
        assert not rows
        original=reset(self,*args,**kwargs)
        from bottle_geometry import static_box_reader
        from utils.transformer import calc_polygon
        manager=self.env.reward_manager
        layout=manager.func_parser.layout_manager
        active,static=score_settings(variant,self.geometry_receipt['static_box_cache'])
        boxes=static_box_reader(layout) if static else layout.get_instance_bbox_vertices
        bind(manager,active,boxes,calc_polygon,rows)
        if active in ('motor','shape-motor'):
            from env.robot_manager.control_manager import MetaControl
            bind_motor(self.env.robot_manager,active,MetaControl)
        return original

    def measured(self,*args,**kwargs):
        result=step(self,*args,**kwargs)
        mark=[[list(i),list(j)]for _,i,j in rows]
        (self.output/'score-80.json').write_text(json.dumps(dict(
            variant=variant,seconds=sum(r[0]for r in rows),calls=len(rows),
            digest=hashlib.sha256(json.dumps(mark).encode()).hexdigest(),per_step=mark)))
        return result
    native_entry.NativeLoop.reset=init
    native_entry.NativeLoop.step=measured
    sys.path.insert(0,str(SRC))
    runpy.run_path(str(SRC/'sim_trial_dojo.py'),run_name='__main__')


def harness(output,route,variant,n,prepare):
    assert route in ('DE','DG') and variant in VARIANTS
    assert output.parent.resolve()==SRC.parent.parent.resolve()
    sys.path.insert(0,str(SRC))
    import sim_split70 as split
    from sim_width65 import s
    real=s.bound
    output.mkdir()
    trace=[]

    def bound(cmd,env,cwd,log,seconds,card):
        cmd=list(cmd)
        cmd[cmd.index(SRC/'sim_trial_dojo.py')]=OPS/'sim_template80.py'
        env={**env,'DOJO_SCORE80':variant}
        assert card==s.CASES[route][0] and int(env['CUDA_VISIBLE_DEVICES'])==card==int(env['ROBODOJO_RENDER_GPU'])
        assert '--/crashreporter/enabled=false' in cmd[cmd.index('--kit_args')+1]
        if prepare:
            cfg=s.read(log.parent/'native.json')
            import numpy as np
            with np.load(cfg['sim_trial']['tape'],allow_pickle=False)as tape:
                actions=tape['actions']
                assert len(actions)==cfg['num_envs']==(8 if route=='DE'else 16)
                trace.append(dict(card=card,width=len(actions),ticks=actions.shape[1],
                    digest=hashlib.sha256(actions.tobytes()).hexdigest()))
            return
        return real(cmd,env,cwd,log,seconds,card)

    s.bound=bound
    try:
        if prepare:
            from sim_reset67 import local_diagnostics
            import shutil
            s.bound=local_diagnostics(bound)
            deck=output.parent/'accel59/width'/route
            for j,size in enumerate(split.plan(route,n)):
                for i in range(size):
                    rank=i%(2 if route=='DE'else 4)
                    d=output/f'p{j}-{i}'
                    d.mkdir()
                    shutil.copyfile(deck/str(rank)/'tape.npz',d/'tape.npz')
                    s.dojo(d/'case',route,'ref',s.CASES[route][0],shard=rank)
            s.save(output/'controls.json',trace)
            print(route,variant,len(trace),sum(m['width']for m in trace),flush=True)
        else:
            split.run(output,route,n)
    finally:
        s.bound=real


if __name__=='__main__':
    if 'DOJO_SCORE80' in os.environ:worker()
    else:
        out,route,variant,n,action=sys.argv[1:]
        assert action in ('prepare','live')
        harness(Path(out),route,variant,int(n),action=='prepare')
