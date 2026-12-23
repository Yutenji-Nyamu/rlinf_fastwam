"""Cache-size estimates only. Do not change sampling or allocate a full bank."""
from plan158 import D,M,G,read,write
import numpy as np,collections,sys,time,traceback
KV=17842176
VIS=3145728
def measure(actual):
    data=read(M/('pixels158.json' if actual else 'commands158.json'))
    rows=[r for r in read(D/'manifest.json')if r['style']!='recovery']
    assert sum(len(r['starts'])for r in rows)==94283
    values=[]
    if actual:
        with np.load(D/'pixel-index158.npz')as z:pix={k:z[k]for k in z}
    for splits in (2,3,4):
        stats=[]
        seen=set()
        for n in range(splits):
            keys=0
            uses=collections.Counter()
            seeds=set()
            img=set();kv=set();groups=set()
            for r in rows:
                for i,t in enumerate(r['starts']):
                    if (t+r['seed'])%splits!=n:continue
                    assert (r['key'],i)not in seen
                    seen.add((r['key'],i))
                    uses[r['style']]+=1
                    keys+=1 if r['style']=='follow'else 2
                    seeds.add(r['seed'])
                    if r['style']=='follow'and r['focus'][0]<=t<=r['focus'][1]:groups.add(r['group'])
                    if actual:
                        view,*suffix=pix[r['key']][i]
                        img.add(view);kv.update(suffix)
            naive=(sum(uses.values())*VIS+keys*KV)/2**30
            stats.append(dict(frames=sum(uses.values()),keys=keys,raw_gib=round(naive,2),
                            unique_gib=round((len(img)*VIS+len(kv)*KV)/2**30) if actual else None,
                            groups=len(groups),seeds=len(seeds)))
        assert len(seen)==94283
        values.append(dict(parts=splits,blocks=stats))
    result=dict(all_without_reuse_tib=round(155385*KV/2**40,3),source=data['basis'],extra_unique_gib=round((data['contexts']*KV+data['images']*VIS)/2**30,2),
                blocks=values,allocation=False,changes_to_active_sampler=False)
    print(result,flush=True)
    write(M/('capacity_pixels158.json'if actual else 'capacity158.json'),result)
def reactor():
    # The single CPU reader is diagnostic only. Never start a job or hold up the queue.
    for _ in range(1440):
        if (D/'handoff.json').exists() and read(D/'handoff.json')['phase'].endswith('return_to_eval154'):break
        time.sleep(30)
    else:raise TimeoutError('no handoff receipt')
    report=dict(phase=read(D/'handoff.json')['phase'],trials=[],images=False)
    if (M/'short158.json').exists():report['trials']=read(M/'short158.json')['trials']
    if (D/'capture.json').exists():
        import map158
        map158.main(True)
        measure(True)
        data=read(M/'pixels158.json')
        report.update(images=True,pairs=read(D/'capture.json')['paired'],counts=data['options_hist'],
                      same_with_different_output=data['tagged_ambiguities']+data['zero_ambiguities'])
    write(M/'post158.json',report)
if __name__=='__main__':
    measure(False)
    if sys.argv[1]=='start':reactor()
