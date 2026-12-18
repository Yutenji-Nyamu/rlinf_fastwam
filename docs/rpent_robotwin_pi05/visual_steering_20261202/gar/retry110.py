"""Compare the same tabletop cue on the first image and the first regrasp call.
All positions here are offline overlays. Truth is never passed to grasp_pose.
"""
import json, sys
from pathlib import Path
import numpy as np
from action_bridge import project
from grasp110 import grasp_pose
from vision108 import ObjectRGB

def measure(head, camera, finder, xyz):
    p=grasp_pose(head,camera,finder)
    return dict(truth_uv=project(xyz,camera).round(1).tolist(),
                grasp_uv=project(np.r_[p[:2],xyz[2]],camera).round(1).tolist(),
                error_mm=round(1000*float(np.linalg.norm(p[:2]-xyz[:2])),1))

def read_scene(path):
    info=json.loads((path/'initial.json').read_bytes())
    rows=[json.loads(k) for k in (path/'chunks.jsonl').read_text().splitlines()]
    steps=[c['start'] for c in rows if 'regrasp' in c['route']]
    if not steps:return
    with np.load(path/'scorer.npz') as f:
        pos=f['step_xyz_tcp_grip_qpos'][steps[0]-1,1:4]
    for t,xyz in [(0,np.array(info['xyz'][0])),(steps[0],pos)]:
        with np.load(path/f'input-{t:04}.npz') as x:
            yield t,x['head'],info['camera'],xyz

if __name__=='__main__':
    from vision108 import inputs
    finder=ObjectRGB.fit([x[1]for x in list(inputs(Path(sys.argv[2])))[:32]])
    rows=[]
    for p in sorted(Path(sys.argv[1]).glob('seed-*')):
        for t,h,c,x in read_scene(p):
            rows.append(dict(seed=int(p.name[5:]),step=t,**measure(h,c,finder,x)))
    print(json.dumps(rows,indent=2))
