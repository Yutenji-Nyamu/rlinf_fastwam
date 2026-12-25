"""Add two causal checks to the visual baseline. Never use a future state as an input."""
from visual176 import *
def test():
    data=np.load(O/'features.npz')
    x,z=data['x'],data['z'];keys=z[:,0].astype(int)
    old=z[:,4]
    y=~np.isin(old,['review','continue'])
    changed=np.isin(z[:,6],['prefix','regenerated','fresh_open'])
    # Pending recheck is known before the proposal. Use a fixed grouped split.
    pending=(z[:,8]=='True')|(z[:,9]=='True')|(old=='reacquire')
    pm=np.ones(len(z))
    for tr,te in GroupKFold(n_splits=4).split(x,y,groups=keys):
        tr=tr[~pending[tr]];te=te[~pending[te]]
        est=ExtraTreesClassifier(n_estimators=96,min_samples_leaf=2,class_weight='balanced',n_jobs=2,random_state=176)
        pm[te]=est.fit(x[tr],y[tr]).predict_proba(x[te])[:,1]
    np.save(O/'scores.npy',pm)
    early=z[:,1]=='0'
    # Total predicted travel of either gripper, relative to the observation.
    grasp=np.max(x[:,[112+6,112+13]],axis=1)>=.5
    out={}
    for model,mask in [('all',np.ones(len(y),bool)),('fast93',(z[:,2]=='93000')&(z[:,3]=='6')),('fast2',z[:,3]=='13')]:
        out[model]=dict(total=int(mask.sum()),changes=int((mask&changed).sum()))
        for tag,guard in [('vision',pending),('opening',pending|early),('both',pending|early|grasp)]:
            rows=[]
            for cut in [.01,.05]:
                bypass=mask&~guard&(pm<cut)
                actual=bypass&changed
                rows.append(dict(cut=cut,bypassed=int(bypass.sum()),alert_miss=int((bypass&y).sum()),change_miss=int(actual.sum()),
                    missed_by_reason=dict(collections.Counter(z[actual,5])),examples=z[actual,:7][:3].tolist()))
            out[model][tag]=rows
    assert out['all']['vision'][0]['bypassed']==json.loads((O/'visual.json').read_bytes())['images_state_plan']['all'][0]['bypassed']
    (O/'gates.json').write_text(json.dumps(out))
if __name__=='__main__':
    os.nice(15)
    test()
