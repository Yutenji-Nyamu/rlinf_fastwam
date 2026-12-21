"""Retrieve telemetry and issued jaw commands. Reset and physical targets use their own fields."""
import numpy as np
from pathlib import Path
import json
import io,sys,base64


def collect(base):
    out={}
    info={}
    for n,d in [(1,base/'trial140/before/selection'),(10,base/'raw-selection')]:
        selected=json.loads((d/'selected.json').read_bytes())
        assert selected['step']==50000
        for f in (d/'rollouts'/selected['label']/'formal/A').glob('seed-*'):
            k=str(n)+'_'+f.name[5:]
            v=json.loads((f/'initial.json').read_bytes())
            r=json.loads((f/'result.json').read_bytes())
            with np.load(f/'scorer.npz') as a:
                w=a['step_xyz_tcp_grip_qpos'][:300]
            jaw=np.concatenate([np.load(x)['actions'][:50,6] for x in sorted(f.glob('input-????.npz'))[:6]])
            info[k]=dict(win=r['native_success'],steps=r['steps'],origin=v['xyz'])
            out[k]=np.c_[w,jaw[:len(w)]]
    b=io.BytesIO()
    assert len(info)==384
    np.savez_compressed(b,meta=json.dumps(info),**out)
    return b.getvalue()

if __name__=='__main__':
    print(base64.b64encode(collect(Path(sys.argv[1]))).decode())
