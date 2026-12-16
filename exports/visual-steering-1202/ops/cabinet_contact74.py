import sys,os
from pathlib import Path
from collections import Counter
import json,numpy as np
replay=Path(__file__).with_name('cabinet_cpu_replay.py')
api=dict(__name__='__main__',__file__=str(replay))
exec(compile(replay.read_text().split('if __name__=="__main__":')[0],str(replay),'exec'),api)
api['enable']()

H=Path(sys.argv[1])
seed=int(sys.argv[2])
a=api['EVALUATION']/f'cabinet-recenter-best-cabinet-train-origin192-v1/formal/A/seed-{seed}'
cut=json.loads((H/'pair.json').read_text())[str(seed)]['recenter-best']['rec']
data=np.load(a/'scorer.npz')['step_xyz_tcp_grip_qpos']
orig=np.load(H/f'candidate-{seed}.npz')['recenter-44500']
prefix=[]
for ch in map(json.loads,(a/'chunks.jsonl').read_text().splitlines()):
    if ch['start']>=cut:break
    prefix.extend(np.load(a/f"input-{ch['start']:04}.npz")['actions'][:ch['end']-ch['start']])
assert len(prefix)==cut
def test(mode):
    ep=api["restore"](seed)
    task=ep.task
    bot=task.robot
    touch=api['touched'](task,[task.object,task.cabinet])
    arm={'fl_link4','fl_link5','fl_link6'}
    camera={'left_camera'}
    hand={'fl_link7','fl_link8'}
    selected={'control':set(),'camera':camera,'forearm':arm,'hand':hand,'all':arm|camera|hand,'sham':arm|camera|hand}[mode]
    cabinet={l.entity for l in task.cabinet.actor.get_links()}
    hist=[];err=0
    for i,cmd in enumerate([*prefix,*orig],1):
        if i==cut+1 and selected:
            # Isolated counterfactual only. Exclude pairs of the two selected sets.
            # Each set is given its own collision bit and still interacts with all ordinary shapes.
            for links,mask in [(bot.left_entity.get_links(),2),(task.cabinet.actor.get_links(),4)]:
                for l in links:
                    if mask==2 and l.name not in selected:continue
                    for s in l.collision_shapes:
                        assert list(s.get_collision_groups())==[1,1,0,0]
                        s.set_collision_groups([1,1,0,0] if mode=='sham' else [mask,mask|1,0,0])
        task.take_action(cmd.astype(np.float64),action_type="qpos")
        state=ep.env._robot_state(ep.sub)
        xyz=api['points'](task)
        row=np.r_[xyz.ravel(),state['left_tcp_pose'][:3],state['right_tcp_pose'][:3],state['left_gripper'],state['right_gripper'],state['qpos_target14']]
        if i<=cut:err=max(err,float(np.max(np.abs(row-data[i-1,1:]))))
        if i>=cut-85:
            pairs=Counter()
            for pair in task.scene.get_contacts():
                u,v=(j.entity for j in pair.bodies)
                if v in cabinet:u,v=v,u
                if u not in cabinet or v.name not in arm|hand|camera:continue
                for point in pair.points:pairs[v.name]+=float(np.linalg.norm(point.impulse))
            drive=np.array(state['qpos_target14'][:6])
            hist.append(dict(t=i-cut,grip=int(touch()[0,0]),jaw=float(row[12]),tip=row[6:9].tolist(),object=xyz[0].tolist(),contacts=dict(pairs),
                cmd_deg=float(np.max(np.abs(drive-cmd[:6]))*180/np.pi),
                err_deg=float(np.max(np.abs(drive-bot.get_left_arm_real_jointState()[:6]))*180/np.pi)))
        if task.eval_success:break
    assert err<1e-5
    stats=dict(seed=seed,mode=mode,cut=cut,matched=err,history=hist)
    (H/f"contacts74-{seed}-{mode}.json").write_text(json.dumps(stats))
    print(seed,mode,err,hist[-1]['err_deg'],flush=True)
for m in (['control','all','sham','forearm','camera','hand']if seed in [563,1008] else ['control']):test(m)
os._exit(0)
