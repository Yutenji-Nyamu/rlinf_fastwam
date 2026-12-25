"""Offline triage. Only the three views, state and *original* proposed action enter a predictor."""
from pathlib import Path
import collections,json,numpy as np, cv2,os
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import ExtraTreesClassifier
M=Path(__file__).resolve().parent
O=M/'round176'
H=M.parent/'handoff170/style-selection159'
cv2.setNumThreads(1)
def collect():
    feats=[];info=[]
    for spec in json.loads((H/'selected152.json').read_bytes()):
        for r in sorted((H/'rollouts'/spec['label']/'formal/A').glob('seed-*/reaction.jsonl')):
            for line in r.read_text().splitlines():
                z=json.loads(line)
                t=z['start'];c=z['decision']
                fn=r.parent/f'proposal-{t:04d}.npy'
                with np.load(r.parent/f'input-{t:04d}.npz')as a:
                    q=a['state']
                    if z['outcome']=='regenerated':assert fn.is_file()
                    act=np.load(fn) if fn.exists() else a['actions']
                    assert act.shape==(50,14) and q.shape==(14,)
                    frames=[cv2.resize(im,(10,8),interpolation=cv2.INTER_AREA).reshape(-1)for im in [a['head'],*a['wrists']]]
                    vel=np.diff(np.vstack([q,act]),axis=0)
                    motion=np.r_[q,act[[0,11,23,35,49]].ravel(),(act[-1]-q),abs(vel).max(0),abs(vel).sum(0)]
                    feats.append(np.r_[motion,np.concatenate(frames)].astype('f'))
                info.append([int(z['seed']),t,spec['label'].split('-')[4],int(spec['channel']),c['route'],c.get('reason',''),z['outcome'],c.get('cpu_s',0),bool(z['attempts'] and z['attempts'][0]['mode']=='fresh'),bool(z.get('lift_check'))])
        print(len(info),spec['channel'],flush=True)
    np.savez(O/'features.npz',x=feats,z=info)
def report():
    data=np.load(O/'features.npz')
    x=data['x'];z=data['z']
    keys=z[:,0].astype(int)
    assert len(set(keys))==192 and np.isfinite(x).all()
    old=z[:,4]
    fresh=(z[:,8]=='True')|(z[:,9]=='True')|(old=='reacquire')
    # Do not replace a pending decision from a previous proposal.
    y=~np.isin(old,['review','continue'])
    changed=np.isin(z[:,6],['prefix','regenerated','fresh_open'])
    modes={'all':np.ones(len(y),bool),'fast93':(z[:,2]=='93000')&(z[:,3]=='6'),'fast2':(z[:,3]=='13')}
    out={'rows':len(x),'distinct_seeds':len(set(keys)),'unconditional_recheck':int(fresh.sum()),'folds':4,'checks':{}}
    for m,mask in modes.items():
        out['checks'][m]={'routes':dict(collections.Counter(old[mask])),'outcomes':dict(collections.Counter(z[mask,6])),'observations':int(mask.sum()),'total_flags':int((mask&y).sum())}
    for name,features in [('state_plan',x[:,:126]),('images_state_plan',x)]:
        preds=np.ones(len(x))
        for train,test in GroupKFold(n_splits=4).split(x,y,groups=keys):
            assert not set(keys[train])&set(keys[test])
            train=train[~fresh[train]];test=test[~fresh[test]]
            clf=ExtraTreesClassifier(n_estimators=96,min_samples_leaf=2,class_weight='balanced',n_jobs=2,random_state=176).fit(features[train],y[train])
            preds[test]=clf.predict_proba(features[test])[:,1]
        assert (preds[fresh]==1).all()
        out[name]={}
        for m,b in modes.items():
            vals=[];out[name][m]=vals
            for cut in [.01,.05,.1,.2,.3,.5]:
                bypass=b&(preds<cut)
                miss=bypass&y
                affected=bypass&changed
                vals.append(dict(threshold=cut,bypassed=int(bypass.sum()),missed_alerts=int(miss.sum()),changed_missed=int(affected.sum()),cases=[list(z[i,:7]) for i in np.where(affected)[0][:3]]))
        print(name,flush=True)
    (O/'visual.json').write_text(json.dumps(out))
if __name__=='__main__':
    os.nice(15)
    if not (O/'features.npz').exists():collect()
    report()
