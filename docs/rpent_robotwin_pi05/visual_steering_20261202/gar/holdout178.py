"""Check the previously fixed rule on two additional cohorts. No new model or simulated execution."""
from scene178 import check,observe
from observations177 import M,np,json,os,ARM,fk
from collect178 import V,calibrate
from geometry177 import choose
EXTRA=[('extreme','style-selection152/careful155'),('restart','one-selection149a')]
def files(h):
    return sorted((h/'rollouts').glob('*-reactive-*/formal/A/seed-*/reaction.jsonl'))
def gather(h,tag,finder):
    q=[];z=[];obs=[];seen=0
    for f in files(h):
        cam=json.loads((f.parent/'initial.json').read_bytes())['camera']
        with np.load(f.parent/'input-0000.npz')as a:head0=a['head']
        for row in map(json.loads,f.read_text().splitlines()):
            d=row['decision']
            if (row['attempts'] and row['attempts'][0]['mode']=='fresh') or d['route']=='reacquire':continue
            t=row['start']
            raw=f.parent/f'proposal-{t:04d}.npy'
            with np.load(f.parent/f'input-{t:04d}.npz')as a:
                assert row['outcome']!='regenerated' or raw.exists(), (f.name,t)
                x=np.vstack([a['state'],np.load(raw) if raw.exists() else a['actions']])
                assert x.shape==(51,14)
                q.append(x)
                obs.append(observe(head0,a['head'],a['wrists'][0],cam,finder))
            z.append([row['seed'],t,f.parents[3].name,'-',d['route'],d.get('reason',''),row['outcome'],row['stop'],d.get('cpu_s',0),int(bool(row.get('lift_check')))])
        seen+=1
        if seen%192==0:print(tag,seen,len(q))
    assert seen==576,seen
    q=np.array(q);z=np.array(z,dtype=str)
    xy,o,w,mass=map(np.array,zip(*obs))
    l=np.concatenate([fk(ARM,k[:,:,:6].reshape(-1,6)).reshape(-1,51,3) for k in np.array_split(q,10)])
    np.savez(V/f'{tag}.npz',q=q,z=z,left=l,xy=xy,obs=o,wrist=w,mass=mass)
    hits=np.isin(z[:,6],['prefix','regenerated','fresh_open'])
    scheduled=z[:,9]=='1'
    for method,b in [('before',np.logical_or(*choose(q,l,o,w))&~scheduled),('new',check(q,l,xy,o,w,mass,scheduled))]:
        print(tag,method,len(q),sum(hits),sum(b),sum(b&hits),np.unique(z[b,4],return_counts=True),z[b&hits][:3,:2].tolist())
if __name__=='__main__':
    os.nice(15)
    finder=calibrate()
    for tag,h in EXTRA:
        if not (V/f'{tag}.npz').exists():gather(M.parent/h,tag,finder)
