"""Execute two plans from one trigger state in a CPU replica after checking the entire common prefix."""
from pathlib import Path
import json, os, sys, runpy
import numpy as np

def main(root,seed):
    replay=Path(__file__).with_name('cabinet_cpu_replay.py')
    api=dict(__name__='__main__',__file__=str(replay))
    core=replay.read_text().split('if __name__=="__main__":')[0]
    exec(compile(core,str(replay),'exec'),api)
    api['enable']()
    name='recenter-best'
    row=json.loads((root/'pair.json').read_text())[str(seed)][name]
    for label,action in dict(np.load(root/f'candidate-{seed}.npz')).items():
        if row['rec'] is None:continue
        cut=row['rec']
        folder=api['EVALUATION']/f'cabinet-{name}-cabinet-train-origin192-v1/formal/A/seed-{seed}'
        with np.load(folder/'scorer.npz')as raw:obs=raw['step_xyz_tcp_grip_qpos']
        ep=api['restore'](seed)
        task=ep.task
        contact=api['touched'](task,[task.object,task.cabinet])
        errors=[]; suffix=[]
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
                    suffix.append([j,*map(float,xyz[0]-xyz[1]),float(pos[12]),int(contact()[0,0]),bool(task.eval_success)])
                if task.eval_success:break
        assert len(errors)==cut and max(errors)<1.e-5 and len(suffix)>1
        result=dict(seed=seed,variant=label,at=cut,matched=max(errors),suffix=suffix)
        (root/f'choices-{seed}-{label}.json').write_text(json.dumps(result))
        print(seed,name,cut,max(errors),suffix[-1],flush=True)

if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]))
