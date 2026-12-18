"""Controlled test of initial XY localization. Privileged contact geometry, measured lift."""
import contextlib
import io
import numpy as np
from drawer_tools import functions


def pick_target(actor, xy):
    """Use the official object grasp frames. Choose an overhead approach compatible with the left wrist."""
    from scipy.spatial.transform import Rotation
    # RoboTwin Base_Task.get_grasp_pose, reduced to contact TCP without the planner's 12 cm wrist offset.
    rotate = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    preferred = np.array([.65328148, -.27059805, .65328148, .27059805])
    candidates = []
    for i, spec in enumerate(actor.config["contact_points_pose"]):
        if spec is None:
            continue
        point = actor.get_contact_point(i, "matrix")
        if point is None:
            continue
        r = point[:3, :3] @ rotate
        if r[2, 0] > -.85:
            continue
        quat = np.roll(Rotation.from_matrix(r).as_quat(), 1)
        p = point[:3, 3].copy()
        # Keep the contact offset in the object frame, replace only the world origin XY.
        p[:2] += xy - actor.get_pose().p[:2]
        cost = 1 - abs(quat @ preferred) + np.linalg.norm(point[:2, 3] - actor.get_pose().p[:2])
        candidates.append((cost, np.r_[p, quat]))
    if not candidates:
        raise ValueError("no top contact")
    return min(candidates, key=lambda pair: pair[0])[1]


def reach(robot, initial, target, arm_hint):
    fk, ik = functions(robot)
    previous = np.asarray(arm_hint)
    j = []
    for dz in (.10, 0., .12):
        pose = target.copy()
        pose[2] += dz
        previous = ik("left", pose, previous)
        if np.linalg.norm(fk("left", previous)[:3] - pose[:3]) > .002:
            raise ValueError("unreachable")
        j.append(previous)
    for a, b, count, aperture in ((initial[:6], j[0], 31, 1), (j[0], j[1], 18, 1),
                                  (j[1], j[1], 15, None), (j[1], j[2], 24, 0)):
        for k in range(1, count + 1):
            t = k/count
            cmd = initial.copy()
            cmd[:6] = a + (b-a) * t*t*(3-2*t)
            cmd[6] = (1-t) if aperture is None else aperture
            yield cmd


def pickup(api, seed, xy, arm_hint):
    with contextlib.redirect_stdout(io.StringIO()):
        ep = api["restore"](seed)
        task = ep.task
        pos = api["points"](task)[0].copy()
        tip = pick_target(task.object, np.asarray(xy) if xy is not None else pos[:2])
        state = np.array(ep.env._robot_state(ep.sub)["qpos_target14"],float)
        bits = api["touched"](task,[task.object,task.cabinet])
        both = 0
        for cmd in reach(task.robot,state,tip,arm_hint):
            task.take_action(cmd,action_type="qpos")
            both += int(bits()[0,0] == 3)
        height = float(api["points"](task)[0,2]-pos[2])
        stable = bool(bits()[0,0] == 3)
    return dict(seed=seed, ok=stable and height>.08, double=both, held=stable, mm=round(height*1000,2))




def paired(api,seed,actions,reference,ref_x,folder,calibration,release):
    """Keep demo left actions, replace the entire right side. One change across all seeds."""
    from vision107 import DrawerRGB
    from right_open import right_open
    import io,json,contextlib
    ep=api['restore'](seed)
    task=ep.task
    origin=api['points'](task)
    camera=json.loads((folder/'initial.json').read_bytes())['camera']
    with np.load(folder/'input-0000.npz') as x:
        center_x=DrawerRGB(x['head'],camera,calibration).initial[0] if calibration is not None else origin[1,0]
    cmds=right_open(task.robot,center_x,ref_x,reference)
    q=np.array(ep.env._robot_state(ep.sub)['qpos_target14'],float)
    start=None
    travel=0.
    rel=None
    for i,a in enumerate(actions):
        q[:7]=a[:7]
        if release and start is not None and i>start+10 and q[6]>.001:
            if rel is None:rel=i
            q[6]=min(1.,(i-rel+1)/release)
        if start is None and q[6]<=.5:start=i
        if start is not None:q[7:]=cmds[min(i-start,len(cmds)-1)]
        with contextlib.redirect_stdout(io.StringIO()):
            task.take_action(q.copy(),action_type='qpos')
        xyz=api['points'](task)
        travel=max(travel,origin[1,1]-xyz[1,1])
        if task.eval_success:break
    result = dict(seed=seed, right_start=start+1, steps=i+1, opened=bool(travel>=.125),
                  mm=round(float(1000*travel),3), ok=bool(task.eval_success),
                  release_step=None if rel is None else rel+1,
                  end_mm=np.round(1000*(xyz[0,:2]-xyz[1,:2]),2).tolist())
    if release == 1 and task.eval_success:
        # Post-terminal diagnostic only. Leave official result unchanged.
        bits = api['touched'](task, [task.object, task.cabinet])
        result["after"] = []
        for k in range(1, 201):
            task.robot.set_gripper(1., "left")
            task.scene.step()
            if k in (50, 100, 200):
                post = api["points"](task)
                result["after"].append(dict(frame=k, inside=bool(task.check_success()),
                                            d=np.round((post[0]-post[1])*1000,2).tolist(),
                                            finger=int(bits()[0,0])))
    return result

def main():
    import sys, json
    from pathlib import Path
    from vision108 import ObjectRGB, inputs
    z = Path(sys.argv[1])
    api_path = z.parents[1]/"ops/cabinet_cpu_replay.py"
    api = dict(__name__="__main__", __file__=str(api_path))
    exec(compile(api_path.read_text().split('if __name__=="__main__":')[0], str(api_path), "exec"), api)
    api["enable"]()
    folder = api["EVALUATION"]/"cabinet-placement75-early-36000-cabinet-train-origin192-v1/formal/A"
    demos = dict(json.loads(Path(sys.argv[2]).read_bytes()))
    mode = sys.argv[3]
    part, parts = map(int, sys.argv[4:6])
    if mode in ("pick_rgb", "pick_true"):
        samples = list(inputs(folder))
        finder = ObjectRGB.fit([h for _, h, _, _ in samples[:32]])
        for seed, rgb, camera, _ in samples[32:][part::parts]:
            xy = finder.locate(rgb, camera) if mode == "pick_rgb" else None
            try:
                row = pickup(api, seed, xy, demos[0][60][:6])
            except ValueError as exc:
                row = dict(seed=seed, error=str(exc))
            print(json.dumps(row), flush=True)
    else:
        bank = json.loads((z.parents[1]/"public/cabinet-train-origin192-v1.json").read_bytes())
        cx = bank["by_seed"]["0"]["initial_xyz"][1][0]
        cal = json.loads(Path(__file__).with_name("vision107.json").read_bytes())["calibration"]
        ramp = {"right_true":0, "right_rgb":0, "opening10":10, "opening1":1}[mode]
        for seed in list(demos)[part::parts]:
            row = paired(api, seed, demos[seed], demos[0], cx, folder/f"seed-{seed}",
                         None if mode=="right_true" else cal, ramp)
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
