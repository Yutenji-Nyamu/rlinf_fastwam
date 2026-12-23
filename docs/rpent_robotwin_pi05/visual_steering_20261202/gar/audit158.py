"""Exact frame/time checks of all previously observed rows, rollout references and deduplication bounds."""
from plan158 import D,M,G,read,write,commands
import sys,os,collections,hashlib,itertools,numpy as np,subprocess
def run():
    sys.path.insert(0,str(G/'preview158'))
    import train142 as tr,style_data152 as ds,torch
    from gar_worker117 import targets
    torch.set_num_threads(1)
    _,cfg=tr.prepare('run')
    bank=ds.metadata(cfg)
    cols=ds.channel_index(bank)
    lookup=collections.defaultdict(list)
    counts=collections.Counter()
    qref={}; hashes=set();image=set()
    prefix=collections.defaultdict(list)
    for r in read(D/'plan.json'):
        h=hashlib.sha256(str(r['seed']).encode())
        q=np.load(D/'state'/(r['key']+'.npy'))
        if r['style']=='follow':lookup[r['group']].append(r)
        for t,v in enumerate(commands(r)):
            if r.get('cut',0)<=t<r.get('stop',r['n']):
                k=h.digest()
                image.add(k)
                hashes.add((k,r['text']))
                if r['style']!='follow':hashes.add((k,r['style'],r['text']))
            h.update(np.asarray(v,'<f8').tobytes())
    scores=collections.defaultdict(list)
    for name,rows in lookup.items():
        j=rows[0]['col']
        a=[np.load(D/'state'/(x['key']+'.npy'))for x in rows]
        short=min(map(len,a))
        gap=np.minimum.reduce([abs(q[:short,j:j+6]-p[:short,j:j+6]).max(1)for q,p in itertools.combinations(a,2)])
        goal=rows[0]['goals'][0]
        scores['first'].append(float(np.rad2deg(gap[goal])))
        for r in rows:
            n=next(k for k in bank.info if k['key']==r['key'])
            for g in n['guide']:
                if g:scores['semantic'if g in r['goals']else 'local'].append(float(np.rad2deg(gap[g])))
    old={r['key']:r for r in read(M/'frames155/manifest.json')if r['style']in ds.STYLES}
    lazy=ds.Sources(D,bank.info,bank.pairs,None)
    # Verify the new reader on frames that really exist. Uncaptured pixels are never synthesized.
    grouped={}
    for i,(j,k,drop)in enumerate(bank.pairs):
        entry=bank.info[j]
        if entry['style']=='recovery':continue
        if j not in grouped:grouped[j]=i
    for j,i in grouped.items():
        r=bank.info[j]
        q=np.load(D/'state'/(r['key']+'.npy'))
        if r['style']=='follow':
            with np.load(M/'follow-bank154'/(r['group']+'.npz'))as v:
                ims={r['anchor']:v['rgb']}
                if r['branch']!=.5:
                    t=r['anchor'];y=v['actions'][int(r['branch'])]
                    assert np.array_equal(q[t+1:t+1+len(y)],y)
        else:
            a=old[r['key']]
            old_rgb=np.load(M/'frames155'/(r['key']+'-rgb.npy'),mmap_mode='r')
            ims=dict(zip(a['starts'],old_rgb))
        lazy.arr[j]=ims,q
        for t,x in ims.items():
            unit=1 if r['style']=='follow'else 2
            at=i+unit*(t-r.get('cut',0))
            s=lazy[ds.RAW+at]
            assert np.array_equal(s['observation.state'],q[t])
            l=min(50,r['stop']-t)
            assert np.array_equal(s['action'][:l],q[t+1:t+1+l])
            assert bank.lengths[ds.RAW+at]==l
            for z,b in zip(('cam_high','cam_left_wrist','cam_right_wrist'),x):
                u=s['observation.images.'+z].numpy()
                assert np.array_equal((u.transpose(1,2,0)*255).round().astype('u1'),b)
            if unit==2:
                without=lazy[ds.RAW+at+1]
                assert s['prompt']==ds.mark(r['text'],r['style'])and without['prompt']==r['text']
                assert np.array_equal(s['action'],without['action'])
            else:assert s['prompt']==r['text']
            counts[r['style']]+=1
        lazy.arr.pop(j)
    result=dict(existing=dict(counts),provisional_cache=dict(new_images=len(image),new_kv=len(hashes),
       image_gib=round(len(image)*3/1024,2),kv_gib=round(len(hashes)*18*2*968*256*2/2**30,2),
       naive=round(len(bank.priority)*18*2*968*256*2/2**40,3)),
       degrees={k:dict(n=len(x),minimum=min(x),median=float(np.median(x)),small=sum(y<.1 for y in x))for k,x in scores.items()})
    write(M/'audit158.json',result)
    print(result,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='actual':run()
    else:
        from run152 import PY,env,B
        subprocess.run([PY,'-Bu',__file__,'actual'],env=dict(env(G/'preview158'),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1'),cwd=B,check=True)
