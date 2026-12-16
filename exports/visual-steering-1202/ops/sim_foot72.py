"""Measure whether the two saved rigid-body solutions pivot around the same foot."""
from pathlib import Path
import json, sys
import numpy as np
from scipy.spatial.transform import Rotation

def audit(asset_root,rare,usual):
    layouts=asset_root/'Eval_Layout/RoboDojo/arx_x5/1'
    def items(i):
        result=json.loads((layouts/f'put_bottles_into_dustbin_{i}.json').read_text())['Rigid']['bottle']
        assert [k['label'] for k in result]==[f'bottle{q}' for q in range(4)]
        return result
    a,b=(np.load(source)['0_poses']for source in (rare,usual))
    assert a.shape==b.shape==(8,5,7)
    def rotation(v):return Rotation.from_quat(v[[4,5,6,3]])
    out=[]
    for i in range(8):
        for j,spec in enumerate(items(i)):
            num=spec['category_idx']
            if num!=60:continue
            meta=asset_root/f'Object/RoboDojo/Rigid/bottle/{num:05}/metadata.json'
            vertices=json.loads(meta.read_text())['geometry']['aligned_bbox']['vertices']
            assert spec['scale']==[1,1,1]
            foot=np.array([0.,0.,min(point[2]for point in vertices)])
            x,y=a[i,j],b[i,j]
            d=rotation(x).inv().apply(y[:3]-x[:3])*1000.
            dq=rotation(x).inv()*rotation(y)
            base=d+1000*(dq.apply(foot)-foot)
            out.append(dict(layout=i,index=j,asset=num,center_mm=np.linalg.norm(d),delta_mm=d.tolist(),
                            tilt_deg=dq.magnitude()*180/np.pi,foot_xy_mm=np.linalg.norm(base[:2]),foot_z_mm=base[2]))
    return out

if __name__=='__main__':print(json.dumps(audit(*map(Path,sys.argv[1:]))))
