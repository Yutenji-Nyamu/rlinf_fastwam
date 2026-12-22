"""Check whether two local wrist goals actually admit successful expert trajectories."""
from retime151 import *
from settle151 import play
def shift(q,events,degrees):
    t=np.arange(1,len(q)+1)
    def ramp(key):
        a,b=events[key];u=np.clip((t-a)/(b-a),0.,1.)
        return .5-.5*np.cos(np.pi*u)
    a=q.astype(float).copy()
    a[:,5]+=np.deg2rad(degrees)*(ramp('approach')-ramp('across'))
    assert np.array_equal(np.delete(q,5,axis=1),np.delete(a,5,axis=1))
    for key in ('approach','pick'):
        i=events[key][1]-1
        assert abs(np.rad2deg(a[i,5]-q[i,5])-degrees)<1.e-6
    return a
if __name__=='__main__':
    from cabinet_preview75 import api
    sim=api();v=np.load(H/'retimeinput151.npz')
    info=json.loads((H.parent/'train149a/mix143.json').read_bytes())['all']
    pairs=json.loads((H/'paired136.json').read_bytes())['rows']
    for row in pairs[int(sys.argv[2])::int(sys.argv[3])]:
        i=row['episode'];seed=row['seed'];out={'episode':i,'seed':seed};events=info[i]['events']
        q,s=remap(v[str(i)],events,'original')
        for angle in (-5,5):
            a=shift(q,events,angle)
            with contextlib.redirect_stdout(io.StringIO()):out[str(angle)]=play(sim,seed,a,s)
            gc.collect()
        (H/f'pairs151-{i}.json').write_text(json.dumps(out))
        print(i,seed,out['-5'][:3],out['5'][:3],flush=True)
    os._exit(0)
