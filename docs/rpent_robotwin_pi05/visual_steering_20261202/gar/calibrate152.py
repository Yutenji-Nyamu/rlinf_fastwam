"""Calibrate the closed-loop style metrics against the actions used to build the three labels."""
from pathlib import Path
import numpy as np,json
from metrics152 import paired,measure
def compute():
    here=Path(__file__).resolve().parent
    old,=(here.parent/'one-selection149front').glob('rollouts/*/formal/A')
    manifest=json.loads((here/'frames152/manifest.json').read_bytes())
    rows={k:{} for k in ('normal','fast','careful','lift_high')}
    for v in manifest:
        tag=v['style']
        if tag=='recovery':continue
        seed=v['seed']
        with np.load(old/f'seed-{seed}/executed142.npz')as z:
            offset=z['handle_xyz']-z['drawer_xyz']
            assert np.abs(offset-offset[0]).max()<1e-5
            xyz0=z['drawer_xyz'][0]
        paths={tag:here/v['path']}
        if seed not in rows['normal']:paths['normal']=here/f'variants152/{seed}-normal.npz'
        for k,p in paths.items():
            with np.load(p)as z:
                obj=z['xyz'][:,:3];drawer=z['xyz'][:,3:6];tcp=z['tcp']
                assert np.max(np.abs(xyz0-drawer[0]))<1e-5
                stats=measure(z['commands'][:len(obj)],obj,tcp[:,:3],tcp[:,3:],drawer+offset[0])
                rows[k][seed]=dict(ok=True,**stats)
    assert all(len(x)==34 for x in rows.values())
    out={k:paired(v,rows['normal'])for k,v in rows.items()}
    print(json.dumps(out),flush=True)
    (here/'calibrate152.json').write_text(json.dumps(out,indent=1))
if __name__=='__main__':compute()
