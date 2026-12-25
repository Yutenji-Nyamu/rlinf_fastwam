"""Simple image-space test for a closing gripper. No reference poses, fitting or predictions."""
from observations177 import M,O,json,os,np
def finger_edge(rgb):
    # Empty jaws project near the far right of this wrist view.
    band=rgb[222:235,86:278]
    ink=(band.max(-1)<80).sum(0)>=9
    cols=np.flatnonzero(ink[:-5]&ink[5:])
    return 86+int(cols[0]) if len(cols) else 320
def patch_score(rgb):
    # A texture / colour witness in the upper half, kept away from the bottom black tips.
    patch=rgb[82:151,181:277].astype(np.int16)
    sharp=(np.max(np.abs(np.diff(patch,axis=1)),axis=-1)>35)
    color=np.ptp(patch,axis=2)>55
    return int(sharp.sum()),int(color.sum())
def check(tag,h):
    with np.load(O/f'{tag}.npz') as d:
        z=d['z'];q=d['q'];l=d['left']
    labels={(c['label'].split('-')[4],str(c['channel'])):h/'rollouts'/c['label']/'formal/A' for c in json.loads((h/'selected152.json').read_bytes())}
    edges=np.full((len(q),3),-1,np.int16)
    for i in np.flatnonzero((q[:,:,6].max(1)<.25)&(l[:,:,0].max(1)<-.10)):
        seed,t,step,ch=z[i,:4]
        f=labels[step,ch]/('seed-'+seed)/('input-%04d.npz'%int(t))
        with np.load(f) as a:
            rgb=a['wrists'][0]
            edges[i]=[finger_edge(rgb),*patch_score(rgb)]
    print(tag,len(q),(edges[:,0]>=0).sum(),flush=True)
    np.save(O/f'{tag}_patch.npy',edges)
if __name__=='__main__':
    os.nice(14)
    for tag,h in [('panel','handoff170/style-selection159'),('prior','style-selection152/extension154')]:
        if not (O/f'{tag}_patch.npy').is_file():check(tag,M.parent/h)
