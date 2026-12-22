"""Generate off-screen indicator coordinates. In-frame poses must agree to within 0.01 pixel."""
from pathlib import Path
import json,zipfile,sys
import numpy as np
here=Path(__file__).resolve().parent
outside,films,projections=map(Path,sys.argv[1:])
meta=json.loads(outside.read_bytes())
result={}
visible=outside_arm=outside_grip=grip=0
with zipfile.ZipFile(projections)as zipf:
    for key,data in meta.items():
        paths=json.loads(zipf.read(key+'/pair.json'))['paths'][1]
        source=json.loads((films/(key+'.json')).read_bytes())
        e=result[key]=dict(pose={},jaw={})
        for event in source['events']:
            for cue in event['goals']:
                assert cue['executed']
                t=cue['step']
                if cue['arm']:
                    ray=np.array(data['projection'])@np.r_[cue['world'],1.]
                    assert ray[2]>0
                    p=ray[:2]/ray[2]
                    if cue['image_xy']:
                        assert np.linalg.norm(p-cue['image_xy'])<.01
                        visible+=1
                    else:
                        assert not(0<=p[0]<320 and 0<=p[1]<240)
                        e['pose'][t]=p.round(3).tolist()
                        outside_arm+=1
                else:
                    assert cue['offset']==6 and cue['target']==[1.]
                    grip+=1
                    outside_grip+=int(paths['left_tcp_xyz'][t] is None)
                    for j in range(max(event['t'],t-12),t+1):
                        if paths['left_tcp_xyz'][j] is None:
                            e['jaw'][j]=data['outside_tcp'][str(j)]
assert (visible,outside_arm,grip,outside_grip)==(43,25,33,4)
print(visible,outside_arm,grip,outside_grip)
(here/'edge148.json').write_text(json.dumps(result,separators=(',',':'))+'\n')
