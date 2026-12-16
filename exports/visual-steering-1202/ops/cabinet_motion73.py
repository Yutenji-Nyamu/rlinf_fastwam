"""Compare commanded and achieved motion and contact pairs after the identical handover."""
from pathlib import Path
import json, sys
import numpy as np

def replay_plans(root,seed,variants,tag):
    replay=Path(__file__).with_name('cabinet_cpu_replay.py')
    api=dict(__name__='__main__',__file__=str(replay))
    core=replay.read_text().split('if __name__=="__main__":')[0]
    exec(compile(core,str(replay),'exec'),api)
    api['enable']()
    name='recenter-best'
    row=json.loads((root/'pair.json').read_text())[str(seed)][name]
    for label,action in variants:
        if row['rec'] is None:continue
        cut=row['rec']
        folder=api['EVALUATION']/f'cabinet-{name}-cabinet-train-origin192-v1/formal/A/seed-{seed}'
        with np.load(folder/'scorer.npz')as raw:obs=raw['step_xyz_tcp_grip_qpos']
        ep=api['restore'](seed)
        task=ep.task
        contact=api['touched'](task,[task.object,task.cabinet])
        errors=[]; suffix=[]
        bot=task.robot
        # The dual-arm URDF can expose the same articulation through both handles.
        who={v.entity:'robot/'+v.name for rig in (bot.left_entity,bot.right_entity) for v in rig.get_links()}
        who.update({v.entity:'drawer/'+v.name for v in task.cabinet.actor.get_links()})
        who[getattr(task.object,"actor",task.object)]='item'
        for c in map(json.loads,(folder/'chunks.jsonl').read_text().splitlines()):
            start=c['start']
            if start>cut:break
            with np.load(folder/f'input-{start:04}.npz')as data:acts=data['actions']
            commands=action if start==cut else acts[:c['end']-start]
            for j,a in enumerate(commands,start+1):
                task.take_action(a.astype(np.float64),action_type='qpos')
                state=ep.env._robot_state(ep.sub)
                xyz=api['points'](task)
                pos=np.r_[xyz.ravel(),state["left_tcp_pose"][:3],state["right_tcp_pose"][:3],
                         state["left_gripper"],state["right_gripper"],state["qpos_target14"]]
                if j<=cut:
                    errors.append(float(np.abs(pos-obs[j-1,1:]).max()))
                if j>=cut:
                    pairs=[]
                    for pair in task.scene.get_contacts():
                        if not pair.points:continue
                        a1,a2=(who.get(y.entity,y.entity.name)for y in pair.bodies)
                        pairs.append(sorted([a1,a2]))
                    suffix.append(dict(t=j-cut,real=list(map(float,bot.get_left_arm_real_jointState()[:6])),
                        q=list(map(float,a[:6])),drive=list(map(float,state["qpos_target14"][:6])),
                        tip=list(map(float,pos[6:9])),obj=xyz[0].tolist(),dest=xyz[1].tolist(),
                        jaw=float(pos[12]),grasp=int(contact()[0,0]),contacts=pairs,win=bool(task.eval_success)))
                if task.eval_success:break
        assert len(errors)==cut and max(errors)<1.e-5 and len(suffix)>1
        result=dict(seed=seed,variant=label,at=cut,matched=max(errors),suffix=suffix)
        (root/f'{tag}-{seed}-{label}.json').write_text(json.dumps(result))
        print(seed,name,cut,max(errors),suffix[-1],flush=True)

if __name__=='__main__':
    root,seed=Path(sys.argv[1]),int(sys.argv[2])
    plans = dict(np.load(root/f'candidate-{seed}.npz'))
    old = dict(np.load(root.parent.parent/'sim-261214/accel72'/f'candidate-{seed}.npz'))
    replay_plans(root,seed,[('recenter',plans['recenter-44500']),('task',plans['task']),('task1',old['one'])],'motion')
