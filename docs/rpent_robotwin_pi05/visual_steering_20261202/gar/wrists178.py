"""Read a small patch ahead of the fingertips, using only the measured left wrist RGB."""
from observations177 import np,M,O,os,json
from collect178 import SOURCES,V
G=M.parent
def pathdict(tag):
 h=G/dict(SOURCES)[tag]
 return {(s['label'].split('-')[4],str(s['channel'])):h/'rollouts'/s['label']/'formal/A' for s in json.loads((h/'selected152.json').read_bytes())}
def frame(z,dirs):
 seed,t,step,ch=z[:4]
 return dirs[step,ch]/('seed-'+seed)/('input-%04d.npz'%int(t))

def area(w):
    return (w[120:160,180:250].max(axis=2)<150).mean()
if __name__=='__main__':
    os.nice(15)
    for tag,h in SOURCES:
        dirs=pathdict(tag)
        with np.load(O/f'{tag}.npz') as a:z,q,left=a['z'],a['q'],a['left']
        keep=(q[:,:,6].max(1)<.25)&(left[:,:,0].max(1)<-.1)
        mass=np.zeros(len(z))
        for i in np.flatnonzero(keep):
            with np.load(frame(z[i],dirs)) as d:mass[i]=area(d['wrists'][0])
        np.save(V/f'{tag}_area.npy',mass)
        print('DONE',tag,len(z),keep.sum())
