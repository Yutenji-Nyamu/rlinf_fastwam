"""Recreate the 34 reference tapes. Verify optional style windows without copying camera data."""
from pathlib import Path
import json
import numpy as np
from label114 import labels, draw_mask
from retime151 import remap
from pace151 import fast

H = Path(__file__).resolve().parent
def source(row):
    import pyarrow.parquet as pq
    f = Path(row['root'])/'data'/('chunk-000/episode_%06d.parquet'%row['episode'])
    return np.asarray(pq.read_table(f,columns=['action'],use_threads=False)['action'].to_pylist())

def validate(q,events,style):
    # Obtain the continuous original action index for each new observation by
    # warping a ramp on exactly the same clock as the whole 14-D tape.
    axis=np.arange(len(q))
    work=np.column_stack((q,axis))
    table,spans=fast(work,events) if style=='balanced' else remap(work,events,style)
    actions=table[:,:-1]; clock=table[:,-1]
    assert actions.shape[1]==14 and np.all(np.diff(clock)>0)
    assert np.array_equal(actions,np.stack([np.interp(clock,axis,c) for c in q.T],axis=-1))
    shifted={key:(a+1,b) for key,(a,b) in spans.items()}
    for old,new in zip(labels(events),labels(shifted)):
        for (a,an),(b,bn) in zip(old,new):
            assert an==bn and clock[b-1]==a-1 and np.array_equal(actions[b-1],q[a-1])
    starts=np.arange(len(clock))
    padding=starts[:,None]+np.arange(50)>=len(clock)
    prev=draw_mask(shifted,starts,0)
    for k in range(1,5):
        curr=draw_mask(shifted,starts,k)
        assert not np.any(curr[padding]) and not (prev&~curr).any()
        prev=curr
    capacity=prev[:,:,[0,6,7,13]].sum((1,2))
    return dict(n=len(clock),goals=sum(map(len,labels(shifted))),capacity=np.bincount(capacity,minlength=5).tolist(),
                stops={key:pair[1] for key,pair in shifted.items()},rate=[float(v) for v in np.round(np.quantile(np.diff(clock),[0,1]),5)])

if __name__=='__main__':
    meta=json.loads((H.parent/'train149a/mix143.json').read_bytes())['all']
    pairs=json.loads((H/'paired136.json').read_bytes())['rows']
    values={}; results=[]
    for pair in pairs:
        i=pair['episode']; row=meta[i]
        assert i==row['episode'] and row['pool']=='raw'
        a=source(row)
        assert len(a)==row['spans'][0][1]
        values[str(i)]=a
        z=dict(episode=i,seed=pair['seed'])
        for style in ('original','balanced','careful'):
            z[style]=validate(a,row['events'],style)
        results.append(z)
    f=H/'retimeinput151.npz'
    if f.exists():
        with np.load(f)as current:
            assert set(current.files)==set(values)
            assert all(np.array_equal(current[k],v) for k,v in values.items())
    else:np.savez(f,**values)
    (H/'style_input151.json').write_text(json.dumps(results,separators=(',',':')))
    print(len(results),sum(x[s]['n'] for x in results for s in ('original','balanced','careful')))
