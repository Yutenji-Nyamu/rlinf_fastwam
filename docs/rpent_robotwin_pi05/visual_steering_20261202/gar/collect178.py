"""Reconstruct observations on disk. Privileged traces only enter reference_* (offline scoring)."""
from observations177 import M,O,json,os,np,rail
from vision108 import ObjectRGB
import time
V=M/'round178'
SOURCES=[('panel','handoff170/style-selection159'),('prior','style-selection152/extension154'),('early','style-selection152')]
def episodes(h):
    for s in json.loads((h/'selected152.json').read_bytes()):
        for f in sorted((h/'rollouts'/s['label']/'formal/A').glob('seed-*/reaction.jsonl')):
            yield s['label'].split('-')[4],str(s['channel']),f.parent
def calibrate():
    # 32 empty-hand views of a fixed workcell, using the previous RGB-only background estimate.
    import itertools
    ref=[]
    for _,_,f in itertools.islice(episodes(M.parent/SOURCES[0][1]),32):
        with np.load(f/'input-0000.npz') as a:ref.append(a['head'])
    return ObjectRGB.fit(ref)
def measure(tag,h,finder):
    with np.load(O/f'{tag}.npz') as d:z=d['z']
    seen,rows=0,0
    start=time.time()
    xy=np.full((len(z),2),np.nan)
    edge=np.zeros(len(z),bool)
    # offline references for errors, never passed to rules
    truth=np.zeros((len(z),9))
    for step,ch,f in episodes(h):
        a=json.loads((f/'initial.json').read_bytes());seed=str(a['seed'])
        with np.load(f/'input-0000.npz') as d:
            try:
                center,flags=finder.estimate(d['head'],a['camera'])
            except ValueError:
                center=np.array([np.nan]*2);flags={'missing':True}
        startrow=rows
        while rows<len(z) and [seed,step,ch]==z[rows,[0,2,3]].tolist():rows+=1
        assert startrow<rows
        sl=slice(startrow,rows)
        xy[sl]=center
        edge[sl]=any(flags.values())
        t=z[sl,1].astype(int)
        with np.load(f/'executed142.npz')as trace:
            for k,(key,v) in enumerate(zip(['object_xyz','drawer_xyz','left_tcp_xyz'],[*a['xyz'],a['tcp']['left']])):
                truth[sl,k*3:k*3+3]=np.vstack((v,trace[key]))[t]
        seen+=1
        if seen%960==0:print(tag,seen,rows,round(time.time()-start,1))
    assert rows==len(z) and seen==3648
    np.savez(V/f'{tag}_scene.npz',xy=xy,edge=edge,reference_xyz=truth)
    print('DONE',tag,rows,round(time.time()-start,2))
if __name__=='__main__':
    os.nice(14)
    finder=calibrate()
    for tag,h in SOURCES:measure(tag,M.parent/h,finder)
