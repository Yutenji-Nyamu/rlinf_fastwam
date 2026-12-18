"""Project the retained targets and the geometric baseline through the calibrated head camera."""
import json, sys, numpy as np
from pathlib import Path
from drawer_tools import functions
from action_bridge import project
from nested import ranks,interpolate,CHANNELS,thin

def samples(data,fk,camera):
    a=np.array(data["t"],float)
    s=np.array(data["s"],float)
    assert np.array_equal(s[1:],a[:-1])
    panels=[]
    for i in data['starts']:
        x=np.vstack([s[i],a[i:i+50]])[None]
        order=[ranks(x[:,:,sl],50)[0] for sl in CHANNELS]
        variants={}
        for k in (1,2,3,4,5,8,12,16,25,50):
            val,mask=thin(x[0,0],x[0,1:],[k]*4)
            paths=[]
            for c,sl in enumerate(CHANNELS):
                keep=np.zeros((1,51),bool)
                keep[0,0]=True
                keep[0,order[c][:k]]=True
                assert np.array_equal(mask[:,sl.start],keep[0,1:])
                q=interpolate(x[:,:,sl],keep)[0]
                assert np.allclose(q[keep[0]],x[0,keep[0],sl])
                if c<2:
                    xyz=np.stack([fk(('left','right')[c],pt)[:3] for pt in q])
                    paths.append(dict(xy=project(xyz,camera).round(2).tolist(),z=np.round(1000*xyz[:,2],1).tolist(),
                             error=round(float(np.rad2deg(np.mean((x[0,1:,sl]-q[1:])**2)**.5)),3)))
                else:paths.append(dict(open=np.round(q[:,0],4).tolist(),wrong=int(np.sum((q[:,0]>.5)!=(x[0,:,sl.start]>.5)))))
            variants[k]=paths
        panels.append(dict(start=i,order=[r.tolist() for r in order],variants=variants))
    return panels

if __name__=="__main__":
    z=Path(sys.argv[1])
    path=z.parents[1]/"ops/cabinet_cpu_replay.py"
    api=dict(__name__="__main__",__file__=str(path))
    exec(compile(path.read_text().split('if __name__=="__main__":')[0],str(path),"exec"),api)
    api["enable"]()
    ep=api['restore'](0)
    fk,_=functions(ep.task.robot)
    root=api['EVALUATION']/'cabinet-placement75-early-36000-cabinet-train-origin192-v1/formal/A/seed-0'
    camera=json.loads((root/'initial.json').read_bytes())['camera']
    print('camera',camera['intrinsic_K'])
    ex=json.load(sys.stdin)
    print('SAMPLES='+json.dumps(samples(ex,fk,camera)))
