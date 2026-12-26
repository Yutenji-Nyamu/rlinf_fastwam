"""Why did some fast trials take longer? Apply the task predicate to each executed step."""
from collect179 import H,Z,json,np
from release179 import case
def check(seed):
    root=case(seed)
    z0=json.loads((root/'initial.json').read_bytes())['xyz'][0][2]
    with np.load(root/'executed142.npz') as data:
        obj=data['object_xyz']
        xy=abs(obj[:,:2]-data['drawer_xyz'][:,:2])
        rise=obj[:,2]-z0
        placed=(xy<.05).all(1)&(rise>.007)&(rise<.12)
        start=len(rise)-int(np.cumprod(placed[::-1]).sum())
        gr=data['grip'][:,0]
        passed=placed&(gr>.8)
        first=int(np.argmax(passed))+1 if passed.any()else None
        return dict(seed=seed,steps=len(obj),within_to_end=start+1,at_threshold=first,
                gap=len(obj)-start-1,grip300=float(gr[299])if len(obj)>=300 else None)
if __name__=='__main__':
    report=json.loads((Z/'trace179.json').read_bytes())
    rows=[check(int(k))for k in report['slower']]
    print('end',len(rows),sum(r['steps']==r['at_threshold'] for r in rows),np.median([r['gap']for r in rows]))
    (Z/'end179.json').write_text(json.dumps(rows))
