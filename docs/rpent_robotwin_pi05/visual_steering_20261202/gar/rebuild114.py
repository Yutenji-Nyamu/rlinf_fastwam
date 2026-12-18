"""Check whether semantic end poses + phase times alone reproduce an expert's outcome."""
import sys, json, os
from pathlib import Path
import numpy as np
from demo_playback import replay
from label114 import identify


def rebuild(a, smooth, skip_across=False):
    dense=np.vstack([a[0],a])
    v=identify(dense)
    output=np.tile(a[0],(len(a),1))
    for sl,sequence in [(slice(0,6), ('approach','pick','lift','across','place')),
                        (slice(7,13), ('front','align','pull'))]:
        x=dense[0,sl]
        for key in sequence:
            if skip_across and key=='across':
                continue
            b,e=v[key]
            if skip_across and key=='place':
                b=v['across'][0]
            y=dense[e,sl]
            t=np.arange(1,e-b+2)[:,None]/(e-b+1)
            if smooth:
                t=t*t*(3-2*t)
            output[b-1:e,sl]=x+t*(y-x)
            output[e:,sl]=y
            x=y
    for key,idx in [('close',6),('grab',13),('release',6)]:
        b,e=v[key]
        t=np.minimum(1.,15*np.arange(1,e-b+2)/199)
        output[b-1:e,idx]=np.float32(t if key=='release' else 1-t)
        output[e:,idx]=output[e-1,idx]
    assert np.array_equal(output[:,[6,13]],a[:,[6,13]])
    return output


if __name__=='__main__':
    z=Path(sys.argv[1])
    path=z.parents[1]/"ops/cabinet_cpu_replay.py"
    api=dict(__name__="__main__",__file__=str(path))
    exec(compile(path.read_text().split('if __name__=="__main__":')[0],str(path),"exec"),api)
    api["enable"]()
    for seed,arr in json.load(sys.stdin)[int(sys.argv[2])::int(sys.argv[3])]:
        for smooth in (True, False):
            out=rebuild(np.array(arr,float), smooth,os.getenv('SKIP_ACROSS')=='1')
            row=replay(api,seed,out)
            print('ROW114='+json.dumps(dict(row,smooth=smooth)),flush=True)
    os._exit(0)
