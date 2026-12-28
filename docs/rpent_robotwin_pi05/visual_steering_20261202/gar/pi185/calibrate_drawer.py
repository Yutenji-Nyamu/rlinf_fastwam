"""Read-only calibration from independent drawer logs. World-to-camera OpenCV convention."""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def homogeneous(e):
    z=np.zeros(e.shape[:-2]+(4,4), dtype=np.float64)
    z[...,:3,:]=e[...,:3,:]
    z[...,3,3]=1
    return z


def mean_pose(t):
    y=np.eye(4)
    y[:3,:3]=Rotation.from_matrix(t[:,:3,:3]).mean().as_matrix()
    y[:3,3]=t[:,:3,3].mean(0)
    return y


def measured(tcp):
    """[N,2,7] world position + wxyz, captured before each control."""
    a=np.asarray(tcp,dtype=np.float64)
    p=np.broadcast_to(np.eye(4),a.shape[:-1]+(4,4)).copy()
    p[...,:3,:3]=Rotation.from_quat(a[...,[4,5,6,3]].reshape(-1,4)).as_matrix().reshape(a.shape[:-1]+(3,3))
    p[...,:3,3]=a[...,:3]
    return p


def frames(cal, n, tcp=None):
    """Return original resolution K, E plus a valid view mask. Missing cameras are NaN."""
    k=np.broadcast_to(np.asarray(cal['K']), (n,3,3,3)).copy()
    e=np.full((n,3,3,4),np.nan)
    e[:,0]=cal['head']
    if tcp is not None:
        assert tcp.shape==(n,2,7)
        e[:,1:]=(np.asarray(cal['wrist_tcp_to_camera'])@np.linalg.inv(measured(tcp)))[...,:3,:]
    return k.astype('f'),e.astype('f'),np.isfinite(e).all((-1,-2))


def collect(root,seeds):
    data=[]
    for seed in seeds:
        p=root/str(seed)
        m=json.loads((p/'result.json').read_bytes())
        assert m['seed']==seed and not m['errors'] and m['task']=='put_object_cabinet'
        t=[r['start'] for r in m['calls']]+[m['steps']]
        with np.load(p/'tape.npz') as z:
            s,k,e=z['states'][t],z['intrinsic'],z['extrinsic']
        assert len(s)==len(k)==len(e) and len(s[0])==40
        data.append((s,k,e,np.array(t)))
    return tuple(np.concatenate(v) for v in zip(*data))


def fit(data):
    s,k,e,_=data
    mount=homogeneous(e[:,1:])@measured(s[:,26:].reshape(-1,2,7))
    return dict(K=k[0].tolist(), head=e[0,0].tolist(),
                wrist_tcp_to_camera=[mean_pose(mount[:,j]).tolist() for j in range(2)])


def score(expected,estimated):
    a,b=map(homogeneous,(expected,estimated))
    centers=lambda v:np.linalg.inv(v)[...,:3,3]
    dist=1000*np.linalg.norm(centers(a)-centers(b),axis=-1)
    diff=b[...,:3,:3]@a[...,:3,:3].swapaxes(-1,-2)
    angle=np.rad2deg(Rotation.from_matrix(diff.reshape(-1,3,3)).magnitude())
    def metrics(x):
        return dict(median=float(np.median(x)), p95=float(np.percentile(x,95)), max=float(np.max(x)))
    return dict(camera_count=int(dist.size), center_mm=metrics(dist), angle_deg=metrics(angle))


def inventory(home):
    from collections import Counter
    from pyarrow import parquet as pq
    counts=Counter()
    for r in json.loads((home/'joint/dense158/manifest159.json').read_bytes()):
        if r['t']: continue
        with np.load(Path(r['folder'])/'execution.npz')as z:
            if 'physical' in z:
                counts['post_action_physical_'+str(z['physical'].shape[-1])]+=1
            elif 'full_state' in z:
                counts['full_state_'+str(z['full_state'].shape[-1])]+=1
            else: counts['unknown']+=1
    for r in json.loads((home.parent/'train182-joint-32-12/mix143.json').read_bytes())['all']:
        u=Path(r['root'])/'data/chunk-000'/('episode_%06d.parquet'%r['episode'])
        keys=pq.ParquetFile(u).schema_arrow.names
        counts['parquet_with_tcp_column' if any('tcp' in key or 'endpose' in key for key in keys) else 'parquet_no_tcp_column']+=1
    return dict(counts)


def verify(home,arm_dir):
    sys.path.insert(0,str(arm_dir))
    import arm183
    root=home/'mid182/autonomous/100000/0/5'
    seeds=sorted(int(p.name)for p in root.iterdir() if (p/'result.json').exists())
    assert len(seeds)==48
    train,test=seeds[:16],seeds[16:]
    data=collect(root,train)
    cal=fit(data)
    # Use independent seeds and remove reset poses for wrist accuracy.
    s,k,e,t=collect(root,test)
    _,pred,mask=frames(cal,len(s),s[:,26:].reshape(-1,2,7))
    after=t>0
    result=dict(fit_seeds=train,test_seeds=test,fit_frames=len(data[0]),test_frames=len(s),
                K_max_error=float(np.max(abs(k-np.asarray(cal['K'])))),
                head=score(e[:,0],pred[:,0]),calibration=cal)
    expected=e[after,1:]
    result['measured_tcp']=score(expected,pred[after,1:])
    arms=arm183.load(home/'x185/kinematics.npz')
    for label,joints in [('measured_joints',s[after,14:26].reshape(-1,2,6)),
                         ('target_joints',s[after,:14].reshape(-1,2,7)[...,:6])]:
        tcp=np.stack([[arm.fk(q)for arm,q in zip(arms,row)]for row in joints])
        _,ep,_=frames(cal,len(tcp),tcp)
        result[label]=score(expected,ep[:,1:])
        if label=='target_joints':
            tcp[...,:3]=s[after,26:].reshape(-1,2,7)[...,:3]
            _,ep,_=frames(cal,len(tcp),tcp)
            result['measured_xyz_target_rotation']=score(expected,ep[:,1:])
    assert mask.all() and not frames(cal,1)[2][0,1:].any()
    result['drawer_record_inventory']=inventory(home)
    return result


if __name__=='__main__':
    print(json.dumps(verify(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))
