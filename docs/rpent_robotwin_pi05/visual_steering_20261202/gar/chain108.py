"""End-to-end RGB XY + privileged grasp geometry and placement. No live policy or online agent."""
import contextlib
import io
import sys
import json
from pathlib import Path
import numpy as np
from right_open import right_open
from drawer_tools import functions
from grasp108 import pick_target,reach
from vision108 import ObjectRGB,inputs


def episode(api,seed,xy,reference,ref_x,folder,calibration,variant="base"):
    from vision107 import DrawerRGB
    from fixed_policy import Placement,observe
    if variant == "tilt":
        from tilt108 import Tilted as Placement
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
        tip=pick_target(task.object,np.asarray(xy))
        bits=api['touched'](task,[task.object,task.cabinet])
        init=np.array(state()['qpos_target14'],float)
        left=list(reach(task.robot,init,tip,reference[60][:6]))
        for cmd in left[:64]:
            task.take_action(cmd.copy(),action_type="qpos")
        grasp=bool(bits()[0,0]==3)
        cmd=left[63].copy()
        for r in right:
            cmd[7:]=r
            task.take_action(cmd.copy(),action_type="qpos")
        opened=bool(xyz0[1,1]-api["points"](task)[1,1]>=.125)
        for a in left[64:]:
            a[7:]=right[-1]
            task.take_action(a.copy(),action_type="qpos")
        def now():
            return observe(task,state(),api["points"](task),bits())
        obs=now()
        lift=float(obs['xyz'][0,2]-xyz0[0,2])
        ans=dict(seed=seed,grasp=grasp,opened=opened,height=round(lift*1000,1),held=bool(obs['contacts'][0,0]==3),ok=False)
        if lift<.08 or not ans['held'] or not opened:return ans
        try:
            ctrl=Placement(obs,xyz0,*functions(task.robot))
            if variant == "opening1":ctrl.ramp=1
            for k in range(100):
                cmd=ctrl.step(obs)
                task.take_action(cmd.copy(),action_type="qpos")
                obs=now()
                if task.eval_success:break
            err=1000*(obs['xyz'][0]-obs['xyz'][1])
            ans.update(ok=bool(task.eval_success),release=ctrl.open,replan=ctrl.revision,
                       end=np.round(err,1).tolist(),steps=k+228)
        except Exception as exc:
            ans['plan_error']=str(exc)[:110]
        return ans


def main():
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
    variant=sys.argv[5] if len(sys.argv)>5 else "base"
    assert variant in ("base","tilt","opening1")
    selected=set(map(int,sys.argv[6:]))
    for seed,rgb,camera,_ in samples[part::parts]:
        if selected and seed not in selected:continue
        xy=finder.locate(rgb,camera)
        result=episode(api,seed,xy,ref,bank["by_seed"]["0"]["initial_xyz"][1][0],dest/f"seed-{seed}",cal,variant)
        print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()
