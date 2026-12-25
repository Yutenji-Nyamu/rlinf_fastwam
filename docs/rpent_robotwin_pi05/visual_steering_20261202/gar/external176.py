"""Fix gates before checking the earlier 79k/80k series. Cross-fit by initial scene even across checkpoints."""
from pathlib import Path
import numpy as np,json,os
import visual176 as v
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import ExtraTreesClassifier
O=v.O
def summarize(x,z,pm):
    fresh=(z[:,8]=='True')|(z[:,9]=='True')|(z[:,4]=='reacquire')
    changed=np.isin(z[:,6],['prefix','regenerated','fresh_open'])
    new=(z[:,8]!='True')&(z[:,4]!='reacquire')
    transition=x[:,[118,125]].max(1)>=.5
    closed=x[:,[6,13]].max(1)<.5
    start=z[:,1]=='0'
    output={}
    for subset,sel in [('all',new),('fast1',new&(z[:,3]=='6')),('fast2',new&(z[:,3]=='13'))]:
        def audit(bypass):
            k=sel&bypass&~fresh
            danger=k&changed
            return dict(skip=int(k.sum()),miss=int(danger.sum()),review=int((k&(z[:,4]=='review')).sum()),
                share=round(float(z[k,7].astype(float).sum()/max(1,z[sel,7].astype(float).sum())),5),
                example=z[danger,:7][:2].tolist())
        safe=~(start|transition|closed)
        output[subset]=dict(new=int(sel.sum()),changes=int((changed&sel).sum()),
            visual=audit(pm<.01),opening=audit((pm<.01)&~start),
            opening_jaw=audit((pm<.01)&~start&~transition),
            rules=audit(safe),combined=audit(safe&(pm<.01)))
    return output
def run():
    os.nice(15)
    a=np.load(O/'features.npz');x,z=a['x'],a['z'];p=np.load(O/'scores.npy')
    out={'development':summarize(x,z,p)}
    print('development',out['development']['all'],flush=True)
    v.H=v.M.parent/'style-selection152/extension154'
    v.O=O/'transfer'
    v.O.mkdir(exist_ok=True)
    if not (v.O/'features.npz').exists():v.collect()
    b=np.load(v.O/'features.npz');t,w=b['x'],b['z'];pred=np.ones(len(w))
    fresh=(z[:,8]=='True')|(z[:,9]=='True')|(z[:,4]=='reacquire')
    y=~np.isin(z[:,4],['review','continue'])
    assert set(w[:,0])==set(z[:,0])
    for tr,te in GroupKFold(n_splits=4).split(x,y,groups=z[:,0].astype(int)):
        tr=tr[~fresh[tr]]
        keep=np.isin(w[:,0],np.unique(z[te,0]))
        assert not set(w[keep,0])&set(z[tr,0])
        est=ExtraTreesClassifier(n_estimators=96,min_samples_leaf=2,class_weight='balanced',n_jobs=2,random_state=176)
        pred[keep]=est.fit(x[tr],y[tr]).predict_proba(t[keep])[:,1]
    out.update(validation=summarize(t,w,pred),models=sorted(set(w[:,2])),series=len(json.loads((v.H/'selected152.json').read_bytes())),total=len(w))
    (O/'transfer.json').write_text(json.dumps(out))
    print('external',out['validation']['all'])
if __name__=='__main__':run()
