"""One cold, tool-free RPent SDK call on the stored first observation, no future data."""
import json,time
from pathlib import Path
import numpy as np
from direct import planner,parse,tcp_xyz
from rpent.planner.codex import build_probe_config,run_probe_turn

def run():
    base=Path(__file__).resolve().parent.parent.parent/'handoff182/native186/scores/0/5/0'
    text=json.loads((base/'result.json').read_bytes())['text']
    with np.load(base/'tape.npz') as data:
        rgb=data['images'][0]
        ee=data['inputs16'][0].reshape(2,8)
        cameras=[dict(intrinsic_cv=i.tolist(),extrinsic_cv=e.tolist())
                 for i,e in zip(data['intrinsic'][0],data['extrinsic'][0])]
    model='gpt-6.3-astra'
    ask=planner(run_probe_turn,build_probe_config(None),model,timeout_s=120)
    start=time.monotonic()
    try:
        code=ask(dict(rgb=rgb,ee=ee.tolist(),tcp_xyz=tcp_xyz(ee).tolist(),cameras=cameras,text=text,
                     step=0,last=None,max_t=160,max_calls=12))
        print(json.dumps(dict(decisions=1,model=model,elapsed=time.monotonic()-start,points=parse(code,160))))
    except Exception as e:
        kind=next((s for s in ('unauthorized','login','sign in','401','not supported','not found','429','403','timed out','usage limit','invalid') if s in str(e).lower()),'other')
        print(json.dumps(dict(model=model,elapsed=time.monotonic()-start,exception=type(e).__name__,reason=kind)))
        raise SystemExit(1)

if __name__=='__main__':run()
