"""Read existing independent baseline episodes. Separate stage observations from a causal diagnosis."""
from world182 import A,tasks,read,write,Path,np,os,sys,objects
from collections import Counter
import json
def load(p):
    with np.load(p)as f:
        scene=json.loads(f['scene_points_json'].tobytes())
        q=f['qpos_target14']
        return scene,np.asarray([*f['left_tcp_pose'][:3],*f['right_tcp_pose'][:3]]),q[[6,13]]
def frame(t,s):
    return np.asarray([s[k]['pose_wxyz'][:3]for k in objects[t]])
def classify(t,data):
    x=np.stack([frame(t,r[0])for r in data])
    z=x[:,:,2]-x[0,:,2]
    raised=(z.max(0)>.035)
    scene,_,jaw=data[-1]
    if t==1:
        if not raised[0]:return 'block_not_lifted'
        if x[:,0,0].max()<.025:return 'still_at_handover'
        if x[-1,0,2]<x[0,0,2]-.04:return 'below_table'
        return 'right_side_place_or_release'
    if t==2:
        if not raised[0]:return 'can_not_lifted'
        if np.linalg.norm(x[-1,0,:2]-x[-1,1,:2])>.105:return 'can_away_from_basket'
        if z[:,1].max()<.02:return 'basket_not_raised'
        return 'lift_alignment_or_contact'
    if t==3:
        targets=np.stack([scene['plasticbox']['points'][f'functional:{i}'][:2]for i in (0,1)])
        offset=np.linalg.norm(x[-1,:2,None,:2]-targets,axis=-1).min(1)
        if not raised[:2].all():return 'at_least_one_not_lifted'
        if (offset>=.04).all():return 'both_away'
        if (offset>=.04).any():return 'one_away'
        return 'release_or_final_frame'
    if not raised[0] and not raised[1]:return 'neither_raised'
    if not raised[1]:return 'tea_not_raised'
    if not raised[0]:return 'scanner_not_raised'
    if np.min(z[-1])<.015:return 'lost_height'
    if max(jaw)>.45:return 'partial_open'
    return 'both_raised_scan_alignment'
def main(z):
    info=[]
    for t in (1,2,3,4):
        folder=z/'natural-rollouts'/tasks[t];records=[]
        for file in sorted(folder.glob('seed-*/done.json')):
            r=read(file);n=r['policy_actions']
            if not n:continue
            if r['status']=='natural_success':
                records.append(dict(seed=r['seed'],n=n,state=r['status'],outcome='success'))
                continue
            p=file.parent/'policy/native_steps/policy'
            indices=list(range(0,n,12))
            if indices[-1]!=n-1:indices.append(n-1)
            if not all((p/f'step-{a:06}.npz').is_file()for a in indices):
                records.append(dict(seed=r['seed'],n=n,state=r['status'],outcome='missing_views'));continue
            try:data=[load(p/f'step-{a:06}.npz') for a in indices]
            except KeyError as ex:
                if 'scene_points_json' not in str(ex):raise
                records.append(dict(seed=r['seed'],n=n,state=r['status'],outcome='no_object_trace'))
                continue
            events=classify(t,data)
            records.append(dict(seed=r['seed'],n=n,state=r['status'],outcome=events))
        tally=Counter(x['state']for x in records)
        errors=Counter(x['outcome']for x in records if x['state']!='natural_success')
        report=dict(task=tasks[t],status=tally,observations=errors,records=records)
        info.append(report);write(A/'history182.json',info);print(tasks[t],tally,errors,flush=True)
if __name__=='__main__':
    os.nice(12);main(Path(sys.argv[1]))
