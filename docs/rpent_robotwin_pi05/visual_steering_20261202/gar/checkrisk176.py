"""Audit which proposals could actually start a new rollout and how many old decisions a bypass misses."""
from visual176 import *
def audit():
    z=np.load(O/'features.npz')['z']
    scores=np.load(O/'scores.npy')
    tags=[];groups=0
    for s in json.loads((H/'selected152.json').read_bytes()):
        for f in sorted((H/'rollouts'/s['label']/'formal/A').glob('seed-*/reaction.jsonl')):
            prev=None;groups+=1
            for row in map(json.loads,f.read_text().splitlines()):
                tag='new'
                if prev and prev['stop']==row['start']:
                    if prev['outcome']=='prefix':tag='handover'
                    elif prev['outcome']=='regenerated':tag='relocate'
                tags.append(tag)
                assert (row['seed'],row['start'])==tuple(map(int,z[len(tags)-1,:2]))
                prev=row
    x=np.load(O/'features.npz')['x']
    tags=np.array(tags)
    assert ((tags!='new')==((z[:,8]=='True')|(z[:,4]=='reacquire'))).all()
    costs=z[:,7].astype(float)
    protect=(tags!='new')|(z[:,9]=='True')
    assert not (scores[protect]<1.).any()
    changed=np.isin(z[:,6],['prefix','regenerated','fresh_open'])
    first=z[:,1]=='0'
    move=x[:,[118,125]].max(axis=1)>=.5
    out={'episodes':groups,'tags':dict(collections.Counter(tags))}
    for label,mask in [('all',tags=='new'),('fast93',(tags=='new')&(z[:,2]=='93000')&(z[:,3]=='6'))]:
        base=mask&changed
        records=dict(primary=int(mask.sum()),actions=int(base.sum()),decisions=dict(collections.Counter(z[mask,4])),
                     changed_outcomes=dict(collections.Counter(z[base,6])))
        for k,guard in [('vision',protect),('opening',protect|first),('both',protect|first|move)]:
            skip=mask&~guard&(scores<.01)
            records[k]=dict(skipped=int(skip.sum()),changed=int((skip&changed).sum()),
                 review=int((skip&(z[:,4]=='review')).sum()),cpu_share=round(float(costs[skip].sum()/costs[mask].sum()),5))
        out[label]=records
    (O/'policy.json').write_text(json.dumps(out))
    print(json.dumps(out))
if __name__=='__main__':audit()
