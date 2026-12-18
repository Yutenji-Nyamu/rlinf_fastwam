"""GAR 2026-12-18. Check action and camera interfaces from paired real simulation records."""
from pathlib import Path
from collections import Counter
import sys, json
import numpy as np
from action_bridge import project, pixel_to_world, apply_known, visible_targets, pose_error
from drawer_tools import give_targets

def distance(robot, y):
    return float(np.linalg.norm(np.asarray(robot)[:3]-np.asarray(y)[:3])*100)

def lab(path):
    def load(tag):
        return json.loads((path/f'g106_{tag}.json').read_bytes())
    imgs, log, strict, best=[load(s)for s in ('preview','true','solve','flex')]
    lengths, checkpoints, centers, angles, routes, tests=[],{},[],[],Counter(),0
    snapshots={}
    repro=[]
    for seed,record in log.items():
        assert record['won'] and record['diff']==0
        lengths.append(record['n'])
        for obs in record['trace']:
            key=f"{seed}-{obs['t']}"
            snapshots[key]=obs
            kind,vals=give_targets(obs,record['start'])
            assert kind==best[key]['rule'] and json.loads(json.dumps([vars(x) for x in vals]))==best[key]['desired']
            routes[kind]+=1
            if kind=='place':
                # Verify the same local object centre follows the new orientation.
                def turn(wxyz,v):
                    w,*u=wxyz
                    return v+2*np.cross(u,np.cross(u,v)+w*v)
                q0=np.array(obs['left'][3:])
                off=np.array(obs['xyz'][0])-np.array(obs['left'][:3])
                local=turn(q0*np.array([1,-1,-1,-1]),off)
                for u,v in zip(vals,best[key]['adjusted']):
                    if u.pose is None:continue
                    actual=np.array(v['pose'][:3])+turn(v['pose'][3:],local)
                    requested=np.array(u.pose[:3])+off
                    centers.append(float(np.linalg.norm(actual-requested)*1000))
                    angles.append(float(np.rad2deg(pose_error(u.pose,v['pose'])[1])))
    panels={}
    valid=['1519-236','1519-150','1519-0','1519-50','1519-100','1519-200','1008-347','563-243','1805-234','1954-240','1176-343']
    for key in valid:
        meta=imgs[key];o=snapshots[key];camera=meta['camera']
        def xy(p):
            return np.round(project(np.array(p)[...,:3],camera),3).tolist()
        for side in ('left','right'):
            tcp=o[side][:3]
            z=np.dot(camera['extrinsic_cv'][2],np.r_[tcp,1])
            repro.append(np.linalg.norm(pixel_to_world(project(tcp,camera),z,camera)-tcp))
        q=np.asarray(meta['joints'][1:])
        for L in range(6):
            for R in range(6):
                def pos(n):return np.linspace(0,50,n+1).round().astype(int)[1:]
                g,m=visible_targets(q,pos(L),pos(R))
                assert m.sum()==6*(L+R)
                noise=np.ones((50,32))*3
                filled=apply_known(noise,g,m)
                assert np.array_equal(filled[:,:14][m],q[m]) and (filled[:,:14][~m]==3).all() and (filled[:,14:]==3).all()
                assert np.array_equal(apply_known(filled,g,m),filled)
                tests+=1
        g,m=visible_targets(q,[2],[],[('left',3),('right',1)])
        assert m[2,6] and m[0,13] and m[1,:6].all() and m.sum()==8
        n=o['end']-o['t']
        a=np.asarray(meta['actual'])[:n]
        assert len(a)==n
        dev=[distance(o[k],meta[k][0])for k in ('left','right')]
        checkpoints[key]=np.round(dev,3).tolist()
        mark=[dict(side=x['side'],t=x['step'],point=xy(x['pose'])if x['pose'] else None,jaw=x['jaw'])for x in best[key]['adjusted']]
        panels[key]=dict(head=meta['head'],rule=best[key]['rule'],route=meta['route'],n=n,dev=np.round(dev,2).tolist(),
            left=xy(meta['left']),right=xy(meta['right']),obj=xy(o['xyz'][0]),goal=xy(o['xyz'][1]),
            l=xy(np.vstack((o['left'][:3],a[:,7:10]))),r=xy(np.vstack((o['right'][:3],a[:,10:13]))),
            gr=np.round(np.stack([q[:,6],q[:,13]],1),3).tolist(),mark=mark)
    stats=dict(rollouts=len(log),steps=sum(lengths),max_diff=max(r['diff'] for r in log.values()),counts=routes,
        cameras=len(repro),xyz_roundtrip_max_m=max(repro),commands_vs_measured_cm=checkpoints,
        n_pose_checks=len(angles),max_center_error_mm=max(centers),max_rot_change_deg=max(angles),median_rot_change_deg=np.median(angles),
        hand_times=dict(Counter('%d-%d'%tuple(len({t['step']for t in row['adjusted']if t['side']==s}) for s in ('left','right'))for row in best.values())),
        all_budgets=tests,place_strict=sum(1 for x in strict.values() if x['rule']=='place'and 'failed' not in x),
        place_adjusted=sum(1 for x in best.values() if x['rule']=='place'and 'failed' not in x))
    assert len(log)==6 and not any('failed' in x for x in best.values())
    return panels, stats

if __name__=='__main__':
    base=Path(sys.argv[1])
    panels,stats=lab(base)
    print(json.dumps(stats))
    (base/'g106_panels.json').write_text(json.dumps(panels,separators=(',',':')),encoding='utf8')
    Path(__file__).with_name('replay106.json').write_text(json.dumps(stats,indent=2),encoding='utf8')
