"""Join the original proposal and the RGB frame at its issue time, keeping scores out of inputs."""
from offline178 import M,np,json,os,calibrate
from observations177 import fk,ARM
from scene178 import observe
W=M.parent/'handoff174'
H=W/'style-selection159'
Z=M/'round179'
def rows():
    for r in json.loads((H/'matrix175.json').read_bytes())['records']:
        key=r['label'].split('-')[4]
        for f in sorted((H/'rollouts'/r['label']/'formal/A').glob('seed-*/reaction.jsonl')):
            yield key,r['style'],f
def proposals(f):
    for row in map(json.loads,f.read_text().splitlines()):
        if row['attempts'] and row['attempts'][0]['mode']=='fresh' or row['decision']['route']=='reacquire':continue
        yield row
def collect():
    q=[];info=[];ob=[];raw=[];finder=calibrate()
    for k,(step,style,f) in enumerate(rows()):
        cam=json.loads((f.parent/'initial.json').read_bytes())['camera']
        with np.load(f.parent/'input-0000.npz')as a:reset=a['head']
        for row in proposals(f):
            r=row['decision'];t=row['start']
            path=f.parent/f'proposal-{t:04d}.npy'
            assert row['outcome']!='regenerated' or path.exists()
            with np.load(f.parent/f'input-{t:04d}.npz')as a:
                plan=np.load(path) if path.exists()else a['actions']
                x=np.vstack([a['state'],plan])
                assert x.shape==(101,14),(x.shape,step,t)
                q.append(x)
                ob.append(observe(reset,a['head'],a['wrists'][0],cam,finder))
            info.append([row['seed'],t,step,style,r['route'],r.get('reason',''),row['outcome'],row['stop'],r.get('cpu_s',0),int(bool(row.get('lift_check')))])
        if k%192==191:print(k+1,len(q))
    assert k+1==2304
    q=np.asarray(q);xy,o,w,mass=map(np.array,zip(*ob))
    l=np.concatenate([fk(ARM,k[:,:,:6].reshape(-1,6)).reshape(-1,101,3)for k in np.array_split(q,12)])
    np.savez(Z/'h100.npz',q=q,l=l,xy=xy,o=o,w=w,mass=mass,z=np.array(info,dtype=str))
    print('done',len(q))
if __name__=='__main__':
    os.nice(14)
    collect()
