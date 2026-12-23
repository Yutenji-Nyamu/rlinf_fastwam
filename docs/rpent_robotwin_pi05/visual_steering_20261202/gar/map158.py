"""Count independent contexts and ambiguous routes without inventing observations.
A command prefix is a conservative identity estimate until render. Only real equal image
bytes plus the same tokenized task/state may share a production cache.
"""
from plan158 import D,M,read,write,commands
import numpy as np,hashlib,collections,sys,os
def main(actual=False):
    rows=read(D/'manifest.json')
    if actual:assert read(D/'capture.json')['rows']['ticks']==98648
    plans=[r for r in rows if r['style']!='recovery']
    no_hint=collections.defaultdict(set)
    guided=collections.defaultdict(set)
    decisions=collections.defaultdict(set)
    bank={};image={};tot=collections.Counter()
    hist=collections.defaultdict(set)
    was=collections.defaultdict(set)
    old={r['key']:r for r in read(M/'frames152/manifest.json')if r['style']=='lift_high'}
    match=collections.Counter()
    paths=[]
    for r in plans:
        key=r['key']
        q=np.load(D/'state'/(key+'.npy'))
        a=commands(r)
        k=str(r['seed'])+'-lift_high'
        if r['style']=='follow'and k in old:
            z=old[k]
            with np.load(M/z['path'])as v:
                if z['n']==r['n'] and np.array_equal(v['commands'][:z['n']],a):match[r['stage']]+=1
        h=hashlib.sha256(str(r['seed']).encode())
        if actual:
            rgb=np.load(D/key/'rgb.npy',mmap_mode='r')
            assert len(rgb)==len(a)
        route=[]
        for t,act in enumerate(a):
            if t>=r['stop']:break
            if t>=r.get('cut',0):
                im=hashlib.sha256(rgb[t]).digest() if actual else h.digest()
                vis=image.setdefault(im,len(image))
                ctx=(vis,q[t].tobytes(),r['text'])
                fp=bank.setdefault(ctx+('',),len(bank))
                if r['style']=='follow':
                    b=r['stage']
                    nt=min(r['stop'],t+50)
                    label=hashlib.sha256(q[t+1:nt+1].tobytes()).digest()
                    route.append([vis,fp])
                    g=r['guide'][t-r['cut']]
                    if g:
                        j=r['col'];m=(g-t,j,q[g,j:j+6].tobytes())
                        guided[fp,m].add(label)
                    else:no_hint[fp].add(label)
                    if r['focus'][0]<=t<=r['focus'][1]:
                        assert g==r['goals'][0]
                        decisions[fp].add(m)
                        hist[b].add(fp)
                    was[b].add(fp)
                else:
                    c=bank.setdefault(ctx+(r['style'],),len(bank))
                    route.append([vis,c,fp])
                tot[r['style']]+=1
            h.update(np.asarray(act,'<f8').tobytes())
        assert len(route)==len(r['starts'])
        paths.append(route)
    name='pixels'if actual else 'commands'
    data=dict(basis=name,rows=sum(tot.values()),images=len(image),contexts=len(bank),
              decision_states=len(decisions),options_hist=dict(collections.Counter(map(len,decisions.values()))),
              focus_by_stage={s:len(v)for s,v in hist.items()},all_by_stage={s:len(v)for s,v in was.items()},
              old_tape_matched=match,zero_ambiguities=sum(len(v)>1 for v in no_hint.values()),
              tagged_ambiguities=sum(len(v)>1 for v in guided.values()),total_guided_contexts=len(guided),
              total_unguided_contexts=len(no_hint),extra_kv_gib=round(len(bank)*17842176/2**30,2),
              vision_gib=round(len(image)*3/1024,2))
    if actual:
        np.savez(D/'pixel-index158.npz',**{r['key']:np.array(k,dtype=np.int32)for r,k in zip(plans,paths)})
    print(data,flush=True)
    write(M/(name+'158.json'),data)
if __name__=='__main__':main(sys.argv[1]=='actual')
