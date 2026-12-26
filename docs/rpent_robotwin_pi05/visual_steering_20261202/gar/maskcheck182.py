"""Check the actual per-row mask, two cache builds and two independent 12-update training runs."""
from pathlib import Path
import os,sys,time,json,shutil,statistics
from cold182 import fingerprint,patch_fill
import numpy as np

def setup():
    from build182 import W,deck
    source=deck(32,12,'cold-reference')
    target=deck(32,12,'cold-mask')
    target.mkdir(exist_ok=True)
    for f in source.iterdir():
        if not f.is_file() or f.suffix not in ('.py','.json'):continue
        if f.name=='train142_worker.py':
            s=patch_fill(f.read_text());compile(s,f.name,'exec')
            (target/f.name).write_text(s)
        else:shutil.copy2(f,target/f.name)
    # In the comparison only, record the actual keys visible to every action query.
    probe=target/'gar_prefix130.py'
    old="                seen.add(idx)"
    text=probe.read_text()
    assert text.count(old)==1
    text=text.replace(old,old+"""
                if idx==0:
                    import numpy as np
                    from pathlib import Path
                    import json
                    folder=Path(__file__).parent
                    mapping=np.load(json.loads((folder/'active159.json').read_bytes())['map'],mmap_mode='r')
                    slots=mapping[[int(key[0])for key in missing]]
                    enabled=mask[...,968:,:968]==0
                    assert mask.shape[-2:]==(1128,1128) and enabled.shape[0]==16
                    visible=enabled.flatten(1,2).any(1)
                    assert torch.all(enabled==visible[:,None,None,:])
                    valid=np.load(folder/'visible.npy',mmap_mode='r+')
                    valid[slots]=visible[indices].to(torch.uint8).cpu().numpy()
                    del valid,mapping
""")
    compile(text,probe.name,'exec')
    probe.write_text(text)
    np.save(target/'visible.npy',np.full((512,968),2,dtype='u1'))
    return target,W/'smoke/active/matched-cold'

def summary(x):
    return {k:fingerprint(x[k][0]) for k in ('ready','index','features','data')}
def diagnose(first,second,folder):
    # VLM cache planar layout: 18 layers, two K/V arrays of 968 tokens by 256 BF16.
    result=dict(total=0,per_slot=[],per_batch=[],per_layer=[0]*18,largest=0.,first=None)
    m=np.memmap(first,'<u2','r',shape=(512,18,2,968,256))
    n=np.memmap(second,'<u2','r',shape=m.shape)
    vis=np.load(folder/'visible.npy')
    assert np.all(vis<=1)
    result.update(accessible=0,masked=0,bad_keys=[],valid_min=int(vis.sum(axis=1).min()),valid_max=int(vis.sum(axis=1).max()))
    for i in range(512):
        diff=m[i]!=n[i];counts=diff.reshape(18,-1).sum(1)
        changed=int(counts.sum());result['total']+=changed
        result['per_slot'].append(changed)
        if not i%32:result['per_batch'].append(0)
        result['per_batch'][-1]+=changed
        if changed:
            by_key=diff.sum(axis=(0,1,3))
            bad=int(by_key[vis[i].astype(bool)].sum())
            result['accessible']+=bad;result['masked']+=changed-bad
            if bad:result['bad_keys'].append([i,int(np.flatnonzero(by_key*vis[i])[0]),bad])
            result['per_layer']=[int(x+y)for x,y in zip(result['per_layer'],counts)]
            a,b=[(v[i][diff].astype('<u4')<<16).view('<f4')for v in (m,n)]
            high=float(np.abs(a-b).max())
            result['largest']=max(result['largest'],high)
            if result['first'] is None:
                result['first']=dict(slot=i,index=[int(t)for t in np.unravel_index(diff.argmax(),diff.shape)],a=float(a[0]),b=float(b[0]))
    del m,n
    return result

def train_test(folder,d,lease):
    from train182 import launch,write,read
    write(d/'lease.json',lease)
    elapsed=launch(folder,'probe')
    result=read(folder/'passed143.json')
    trial=Path(result['job'])
    assert all(row['cache']['warm_batches']>=11 for row in result['rows'])
    rows=[read(trial/f'hash-{r}.json')for r in (0,1)]
    assert all(all(k in row and row[k][0] for k in ('g2','g3','w2','w3','w12')) for row in rows)
    return dict(wall=elapsed,updates=result['updates'],loss=[r['loss']for r in result['rows']],hashes=rows,
                hits=[r['cache']['warm_batches']for r in result['rows']])
def compare(paired=False):
    from train182 import launch,mark,read,W,deck,maps174,write,A
    h,d=setup()
    if paired:
        from lockstep182 import sandbox,resolve
        target=sandbox()
    def proof(name):
        return W/(('controlled-' if paired else '')+name)
    ref=read(W/'cold-reference.json')
    first=read(W/'cold-forward.json')
    assert ref['order']==first['order']==fingerprint(d/'order.npy')
    mark('cache_compare',trial='mask',rows=512)
    with maps174.lease(d,True)as x:
        wall=launch(h,'fill')
        job=max(h.glob('trials/*/probe152'))
        stats=[read(job/f'train143-{k}.json')for k in (0,1)]
        assert all(s['step']==12 and not s['cache']['error']and not s['cache']['conflicts']for s in stats)
        assert Path(x['index'][0]).read_bytes()[::33].count(1)==512
        times=[max(a,b)for a,b in zip(*(s['step_seconds'][3:12]for s in stats))]
        rec=dict(mode='masked',wall=wall,steady=statistics.median(times),timings=times,order=ref['order'],
                    worker=fingerprint(h/'train142_worker.py'),hashes=summary(x),
                    allocated=[s['allocated']for s in stats],reserved=[s['reserved']for s in stats])
        write(proof('cold-mask.json'),rec)
        print('mask',rec,flush=True)
        assert all(ref['hashes'][k]==rec['hashes'][k] for k in ('index','features','ready'))
        with maps174.lease(d,True)as actual:
            fresh=deck(32,12,'cold-reference')
            mark('cache_compare',trial='paired_reference',rows=512)
            spent=launch(fresh,'fill')
            hashes=summary(actual)
            assert all(hashes[k]==rec['hashes'][k] for k in ('index','features','ready'))
            report=dict(wall=spent,first_reference=hashes==ref['hashes'],first_forward=first['hashes']==rec['hashes'],hashes=hashes,
                        difference=diagnose(actual['data'][0],x['data'][0],h))
            write(proof('cold-difference.json'),report)
            print('diff',report['first_reference'],report['first_forward'],report['difference']['per_batch'],flush=True)
            checks=[]
            if report['difference']['accessible']==0:
                # Run an identical optimizer probe on each warmed bank. Never share parameters between runs.
                for kind,bank in [('full',actual),('candidate',x)]:
                    mark('cache_compare',trial='update_'+kind,rows=512)
                    checks.append(resolve(target,d,bank) if paired else train_test(fresh,d,bank))
                    write(proof('cold-training-pair.json'),checks)
                print('paired',[(k,checks[0][k]==checks[1][k])for k in ('loss','updates','hashes')],flush=True)
    gain=1-first['steady']/ref['steady']
    equal=bool(len(checks)==2 and all(checks[0][k]==checks[1][k]for k in ('loss','hashes','updates')))
    if paired and equal:
        equal=checks[0]['inputs']==checks[1]['inputs'] and checks[0]['attention']==checks[1]['attention']==[18,18]
    effective=equal and report['difference']['accessible']==0 and report['difference']['valid_min']>=768
    ok=bool(effective and gain>=.05 and max(first['reserved'])<78 and max(rec['reserved'])<78)
    choice=dict(rows=[ref,rec],gain=gain,same=hashes==rec['hashes'],effective=effective,
                updates_equal=equal,slots=512,forward=ok,variant='mask',pilot=fingerprint(A/'maskcheck182.py'),
                implementation=fingerprint(A/'cold182.py'))
    if paired:choice['control']=fingerprint(A/'lockstep182.py')
    write(proof('guarded182.json'),choice)
    if ok:write(W/'cache-choice.json',choice)
    mark('cache_choice',variant='mask',same=choice['same'],effective=effective,gain=gain,forward=ok)
if __name__=='__main__':print(setup())
