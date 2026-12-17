"""SpatialRT/GBuffer CPU ray audit using only the original RoboTwin view captures.

Render geometry and camera rays using the registered camera at CPU. Evaluate the
effect of decimation, replacing the analytic wrist background with the native
detached one (oracle), and camera intrinsics. Native RGB-D is comparison only.
"""
from pathlib import Path
import json, os, sys
import numpy as np
import cv2
from sim_bake86 import Camera, S, ROOT, SEEDS, reference, packet
from sim_cpu79 import save
from openpi import transforms
import time

def stats(z, truth, ortho):
    raw = np.abs(z - truth)
    valid = (truth < 99) & (truth > .001)
    return dict(n=int(valid.sum()), bad_1mm=int((valid & (raw > .001)).sum()),
                bad_5mm=int((valid & (raw > .005)).sum()), bad_5cm=int((valid & (raw > .05)).sum()),
                median_mm=float(np.median(raw[valid])) * 1000,
                mae_mm=float(np.mean(raw[valid])) * 1000,
                bg_bad=int((valid & ortho & (raw > .005)).sum()),
                fg_bad=int((valid & ~ortho & (raw > .005)).sum()))

from spatialrt.adapters.robolab import _decimate_by_group

def compress(m,c,tag,budget):
    import open3d as o3d
    v,f=m
    if tag=='material':
        _,groups=np.unique(c[f[:,0]],axis=0,return_inverse=True)
        assert np.all(c[f[:,0]]==c[f[:,1]]) and np.all(c[f[:,0]]==c[f[:,2]])
        p,t,*_=_decimate_by_group(v,f,c,np.full(len(v),.4,'f'),None,groups,1700)
        return p.astype('f'),t.astype('i')
    q=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v),o3d.utility.Vector3iVector(f))
    q.remove_duplicated_vertices().remove_duplicated_triangles().remove_degenerate_triangles()
    q=q.simplify_quadric_decimation(budget)
    return np.asarray(q.vertices).astype('f'),np.asarray(q.triangles).astype('i')


def trial(folder):
    assert os.sched_getaffinity(0) <= {47,48,49}
    assert os.getpriority(os.PRIO_PROCESS,0)==19 and os.getenv('CUDA_VISIBLE_DEVICES')==''
    src=S/'accel75/detached'
    camera=Camera(False)
    simple=camera.geo
    with np.load(src/'geo.npz') as f:
        complete=[(f[f'v{j}'].astype('f'),f[f'f{j}'].astype('i')) for j in range(len(simple))]
        cols={k:f[f'c{k}'] for k in (28,29)}
    variants={'current':simple,'full':complete}
    data=dict(rows=[],triangles={},compression_s={},diff=[],rgb={})
    for name in ('material','qem','same','arms'):
        t0=time.perf_counter()
        geo=simple.copy()
        for k in ((23,24,28,29,32,33,36,37,40,41) if name=='arms' else (28,29)):
            budget=len(simple[k][1]) if name in ('same','arms') else 1700
            geo[k]=compress(complete[k],cols.get(k),name,budget)
        assert np.array_equal(geo[29][0],geo[28][0]) and np.array_equal(geo[29][1],geo[28][1])
        variants[name]=geo
        data['compression_s'][name]=time.perf_counter()-t0
    for variant,geo in variants.items():
        data['triangles'][variant]=[sum(len(t)for _,t in geo),len(geo[28][1]),len(geo[29][1])]
    print('geometry',data['triangles'])
    for j in range(0,251,50):
        with np.load(src/f'f{j}.npz') as f:
            m,e,z,empty=[f[k] for k in ('poses','eye','z','empty_z')]
        _,approx=camera.background(m,e,'baked')
        ortho=np.abs(z-empty)<.005
        for variant,geo in variants.items():
            camera.geo=geo
            tags,depth,_=camera.visibility(m,e,approx.copy())
            if variant=='current':
                old=depth.copy()
            elif variant=='full':
                mis=(np.abs(old[0]-z[0])>.005)&(np.abs(depth[0]-z[0])<.005)
                ix,count=np.unique(tags[0][mis],return_counts=True)
                data['diff'].append({str(int(i)):int(c)for i,c in zip(ix,count)})
            rows=[stats(depth[k],z[k],ortho[k]) for k in range(3)]
            data['rows'].append(dict(step=j,method=variant,views=rows))
    save(folder/'geometry.json',data)
    for method in variants:
        rows=[r['views'] for r in data['rows']if r['method']==method]
        print(method,[v[0]['bad_5mm']for v in rows])
    resize=transforms.ResizeImages(224,224)
    def thumb(p):
        return resize({'image':{'head':p}})['image']['head']
    for seed in SEEDS:
        with np.load(ROOT/f'loop86/{seed}.npz') as f:
            m,e,steps=[f[k]for k in ('body','eye','step')]
        base=reference(seed)
        first=packet(base/'input-0000.npz')
        data['rgb'][str(seed)]={}
        for name in ('current','material','qem','same','arms'):
            camera.geo=variants[name]
            camera.reset(seed,m[0],e[0],first)
            results=[]
            rendered=[]
            for j,t in enumerate(steps):
                if j==0: continue
                frame,detail=camera.render(seed,m[j],e[j])
                rendered.append(frame)
                actual=packet(base/f'input-{t:04d}.npz')
                err=np.abs(frame.astype('f')-actual)
                model=np.abs(thumb(frame[0]).astype('f')-thumb(actual[0]))
                results.append(dict(step=int(t),mae=err.mean((1,2,3)).tolist(),
                                     head224=float(model.mean()), unseen=int(sum(q-p for p,q in detail['counts']))))
                if seed in (53,929) and int(t) in (150,200,250):
                    path=folder/f'{seed}-{t}.png'
                    prev=actual[0] if name=='current' else cv2.imread(str(path))[:,:,::-1]
                    cv2.imwrite(str(path),np.hstack([prev,frame[0]])[:,:,::-1])
            np.save(folder/f'{seed}-{name}.npy',np.stack(rendered))
            data['rgb'][str(seed)][name]=results
        save(folder/'geometry.json',data)
        print(seed,[round(float(np.mean([r['head224']for r in results])),3)for results in data['rgb'][str(seed)].values()])
if __name__ == '__main__':
    trial(Path(sys.argv[1]))
