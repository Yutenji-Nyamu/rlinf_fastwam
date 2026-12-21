"""Reuse a free-running expert's own approach height and axis for a stage reset."""
import contextlib, gc, io, json, os, sys
from pathlib import Path
import numpy as np


def retry(run_dir,sim,one,Arm,mode="yaw"):
    records={}
    for p in sorted(run_dir.glob('seed-*/result.json')):
        with np.load(p.parent/'scorer.npz') as f:
            w=f['step_xyz_tcp_grip_qpos']
        r=json.loads(p.read_bytes())
        if np.linalg.norm(w[99,1:3]-w[99,7:9])<=.05:continue
        with contextlib.redirect_stdout(io.StringIO()):
            out=one(sim,run_dir,r['seed'],Arm,mode=mode)
        out.pop('events',None)
        records[r['seed']]=dict(out,original_success=r['native_success'])
        gc.collect()
    return records


if __name__=='__main__':
    from planner119 import Arm
    from route140_retry import one
    from cabinet_preview75 import api
    from cases140 import run
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    print('RETRY140',json.dumps(retry(run(Path(sys.argv[1])),api(),one,Arm,sys.argv[2] if len(sys.argv)>2 else 'yaw')),flush=True)
    os._exit(0)
