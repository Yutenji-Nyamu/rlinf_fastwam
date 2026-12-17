"""Can a per-reset bin transform replace repeated USD queries? CPU archive check."""
import os,sys,json,hashlib
from pathlib import Path
import numpy as np
import sim_dojo95 as d


def main(out):
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and os.nice(0)==19
    assert os.sched_getaffinity(0)=={40,41,42,43}
    s=d.s
    pools=s.runtime(Path.home()/'deployment-20261204/bottle-terminal-fp32-56',d.DR)
    d.setup()
    d.quat,=s.extract(d.DR/'utils/transformer.py',['cal_quat_dis'])
    root=out.parents[1]
    groups={'DE':[],'DG':[],'late':[]}
    for a,b in d.sample_batches(root,pools,d.DR):
        groups[a['route']].append((d.load_layout(a,pools),a,b,None))
    links=iter(d.link_batches(root))
    for a,b in d.timelines(root,pools,d.DR):
        groups['late'].append((d.load_layout(a,pools),a,b,next(links)))
    original=d.Archive.get_state
    result={}
    for tag,batches in groups.items():
        count=equal=0
        unique=set()
        for layout,a,seq,_ in batches:
            for x,_,active in seq:
                for i in active:
                    unique.add(x[i,4].tobytes())
                    equal+=int(np.array_equal(x[i,4],a['x'][i,4]))
                    count+=1
        table={}
        for key in ('reference','shape','freeze'):
            traces=[]
            calls=[0]
            for batch in batches:
                memory={}
                def lookup(obj,is_relative):
                    assert is_relative and obj.j==4
                    if key=='freeze' and obj.i in memory:return memory[obj.i]
                    calls[0]+=1
                    memory[obj.i]=original(obj,is_relative)
                    return memory[obj.i]
                d.Archive.get_state=lookup
                try:traces.append(d.replay(batch,'reference' if key=='reference' else 'static')[0])
                finally:d.Archive.get_state=original
            table[key]=dict(bin_queries=calls[0],trace=hashlib.sha256(repr(traces).encode()).hexdigest())
            if key=='reference':ref=traces
            table[key]['diff_batches']=sum(a!=b for a,b in zip(ref,traces))
        result[tag]=dict(active=count,identical_to_reset=equal,unique_poses=len(unique),variants=table)
        print(tag,result[tag])
    (out/'results.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    where=Path(sys.argv[1])
    where.mkdir()
    main(where)
