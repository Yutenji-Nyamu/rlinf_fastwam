"""Closed-loop physical trials. Uses stored reset RGB only. Placement feedback remains privileged."""
import contextlib
import io
import sys
import json
from pathlib import Path
import numpy as np
from right_open import right_open
from drawer_tools import functions, may_open
from fixed_policy import Placement, observe
from grasp108 import pick_target, reach
from vision107 import DrawerRGB
from vision108 import ObjectRGB, inputs
from vision109 import grasp_pose


class Release(Placement):
    """Retain the prior transfer, change only the blocked-descent branch and the opening target."""
    def __init__(self, obs, origin, fk, solve, relax=False):
        super().__init__(obs, origin, fk, solve)
        self.ramp=1
        self.relax=relax
        self.soft=False

    def check(self,obs):
        obj,drawer=obs['xyz']
        d=obj-drawer
        now=obs['left']
        if self.open is None and may_open(obs):
            self.open=self.i+1
        if self.relax:
            if (self.open is None and self.reason=='relax' and self.i>=self.knots[-1][0]+3
                and obs['contacts'][0,0]==3 and max(abs(d[:2]))<.035 and .01<d[2]<.20):
                if self.soft:self.ramp=5
                self.open=self.i+1
            if (self.open is None and self.revision is None and self.i>=35
                and obs['contacts'][0,0]==3 and obs['blocked']
                and abs(d[0])<.025 and -.03<d[1]<.025 and .11<d[2]<.20):
                center=now.copy()
                offset=[-.009,-.022] if self.soft else [0.,-.012]
                center[:3]+=[offset[0]-d[0], offset[1]-d[1],.004]
                self.replan(obs,[6],[center],'relax')
        elif (self.open is None and self.i>=35 and obs['contacts'][0,0]==3 and obs['blocked']
              and abs(d[0])<.025 and -.03<d[1]<.025 and .11<d[2]<.20):
            self.open=self.i+1
        super().check(obs)


def episode(api,seed,proposal,reference,ref_x,folder,calibration,variant,controller=Release):
    """proposal is an XY estimate in legacy mode and a seven-component TCP otherwise."""
    with contextlib.redirect_stdout(io.StringIO()):
        ep=api['restore'](seed)
        task=ep.task
        xyz0=api['points'](task).copy()
        origin=json.loads((folder/'initial.json').read_bytes())
        assert np.max(abs(np.array(origin['xyz'])-xyz0)) < 1e-5
        with np.load(folder/'input-0000.npz') as x:
            center_x=DrawerRGB(x['head'],origin['camera'],calibration).initial[0]
        right=right_open(task.robot,center_x,ref_x,reference)
        state=lambda: ep.env._robot_state(ep.sub)
        legacy=variant in ('legacy','legacy_relax')
        tip=pick_target(task.object,np.asarray(proposal)) if legacy else np.asarray(proposal)
        bits=api['touched'](task,[task.object,task.cabinet])
        init=np.array(state()['qpos_target14'],float)
        left=list(reach(task.robot,init,tip,reference[60][:6]))
        before=64 if legacy else 88 if variant in ('lift','settle') else 0
        cmd=init.copy()
        for i,a in enumerate(left[:before]):
            cmd=a.copy()
            task.take_action(cmd.copy(),action_type="qpos")
            if i==63:grasp=bool(bits()[0,0]==3)
        for r in right:
            cmd[7:]=r
            task.take_action(cmd.copy(),action_type="qpos")
        opened=bool(xyz0[1,1]-api["points"](task)[1,1]>=.125)
        for i,a in enumerate(left[before:],before):
            a[7:]=right[-1]
            task.take_action(a.copy(),action_type="qpos")
            if i==63:grasp=bool(bits()[0,0]==3)
        def now():
            return observe(task,state(),api["points"](task),bits())
        obs=now()
        lift=float(obs['xyz'][0,2]-xyz0[0,2])
        ans=dict(seed=seed,grasp=grasp,opened=opened,height=round(lift*1000,1),held=bool(obs['contacts'][0,0]==3),ok=False)
        if lift<.08 or not ans['held'] or not opened:return ans
        try:
            ctrl=controller(obs,xyz0,*functions(task.robot),relax=variant in ('legacy_relax','relax','lift','settle'))
            ctrl.soft=variant=='settle'
            for k in range(100):
                cmd=ctrl.step(obs)
                if ctrl.open==k+1:ans['start_mm']=np.round((obs['xyz'][0]-obs['xyz'][1])*1000,1).tolist()
                task.take_action(cmd.copy(),action_type="qpos")
                obs=now()
                if task.eval_success:break
            err=1000*(obs['xyz'][0]-obs['xyz'][1])
            ans.update(ok=bool(task.eval_success),release=ctrl.open,replan=ctrl.revision,
                       end=np.round(err,1).tolist(),steps=k+228)
            if ans['ok']:
                for t in range(200):
                    task.robot.set_gripper(1.,'left')
                    task.scene.step()
                post=api['points'](task)
                ans['inside']=bool(task.check_success())
                ans['settled_mm']=np.round(1000*(post[0]-post[1]),1).tolist()
        except Exception as exc:
            ans['plan_error']=str(exc)[:110]
        return ans


def main(pose_finder=grasp_pose, controller=Release):
    z=Path(sys.argv[1])
    path=z.parents[1]/"ops/cabinet_cpu_replay.py"
    api=dict(__name__="__main__",__file__=str(path))
    exec(compile(path.read_text().split('if __name__=="__main__":')[0],str(path),"exec"),api)
    api["enable"]()
    bank=json.loads((z.parents[1]/"public/cabinet-train-origin192-v1.json").read_bytes())
    cal=json.loads(Path(__file__).with_name("vision107.json").read_bytes())["calibration"]
    ref=dict(json.loads(Path(sys.argv[2]).read_bytes()))[0]
    part,parts=map(int,sys.argv[3:5])
    dest=api["EVALUATION"]/"cabinet-placement75-early-36000-cabinet-train-origin192-v1/formal/A"
    samples=list(inputs(dest))
    finder=ObjectRGB.fit([h for _,h,_,_ in samples[:32]])
    variant=sys.argv[5] if len(sys.argv)>5 else "lift"
    assert variant in ("legacy","legacy_relax","vision","relax","lift","settle")
    selected=set(map(int,sys.argv[6:]))
    for seed,rgb,camera,_ in samples[part::parts]:
        if selected and seed not in selected:continue
        xy=finder.locate(rgb,camera) if variant.startswith("legacy") else pose_finder(rgb,camera,finder)
        result=episode(api,seed,xy,ref,bank["by_seed"]["0"]["initial_xyz"][1][0],dest/f"seed-{seed}",cal,variant,controller)
        print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()
