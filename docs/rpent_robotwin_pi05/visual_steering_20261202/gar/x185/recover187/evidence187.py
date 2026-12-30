"""Capture source and exposure receipts for the independent 187 pool. No training."""
from cohort187 import *
import sys,time,hashlib,numpy as np
HOME=H/'pool187'
N,L,E=640086,846895,2923
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as fp:
        for chunk in iter(lambda:fp.read(4194304),b''):h.update(chunk)
    return h.hexdigest()
def exposure(h):
    x=h/'x186'
    meta=read(x/'prepared50.json')
    source=read(h/'admitted.json')
    lookup=np.load(x/'lookup.npy',mmap_mode='r')
    arr=np.load(x/'draws50.npy',mmap_mode='r')
    parent=np.load(H/'poolplus186/full/x186/draws50.npy',mmap_mode='r')
    assert arr.shape==parent.shape==(12800000,) and len(source)==58
    assert np.array_equal(np.flatnonzero(arr!=parent),np.flatnonzero(arr>=L))
    pos=np.flatnonzero(arr>=L)
    ix=arr[pos];eps=lookup[ix,0]-E
    steps=pos//256+1
    counts=np.bincount(eps).tolist()
    assert min(counts)>0 and len(counts)==58
    by_update={}
    for step in [1,16,250,1000,2500,30000,50000]:
        take=steps<=step
        by_update[step]=dict(draws=int(take.sum()),episodes=len(np.unique(eps[take])),
                             unique=len(np.unique(ix[take])),rank=np.bincount(pos[take]%2,minlength=2).tolist())
    summary=[]
    for j,r in enumerate(source):
        k=eps==j
        index=ix[k]
        assert np.all(lookup[index,1]-r['cut']==index-r['start'])
        assert np.all(lookup[index,3]-r['physical']==index-r['start'])
        assert r['draws']==np.count_nonzero(steps[k]<=30000)
        summary.append(dict(key=r['key'],task=r['t'],seed=r['seed'],cut=r['cut'],n=r['n'],starts=r['starts'],
            index=r['start'],physical=r['physical'],count=len(index),first_step=int(steps[k].min()),
            unique=len(np.unique(index)),takeover=int((lookup[index,1]==r['cut']).sum())))
    hashes={k:sha(x/k)for k in ['draws.npy','draws50.npy','proprio.npy','actions.npy','lookup.npy','prompts.json','sources.json']}
    for k in ['lengths.npy','catalog.npy']:hashes[k]=sha(h/'joint185'/k)
    assert hashes['draws50.npy']==meta['draws'] and hashes['actions.npy']==meta['actions_sha256']
    return dict(records=summary,at=by_update,digests=hashes,first_all=max(r['first_step']for r in summary),
        hits=len(ix),count_distinct=len(np.unique(ix)),cut_hits=sum(r['takeover']for r in summary),
        producer='cpu_exposure_audit')
def full():
    h=HOME/'full'
    while not(h/'check187.json').exists():
        if (D/'hold').exists():raise SystemExit('hold')
        time.sleep(4)
    formal=exposure(h)
    draft=read(D/'draw_audit.json')
    assert json.loads(json.dumps(formal))==draft
    crc=read(h/'check187.json');teacher=read(h/'pi185/labels185.json')
    assert crc['semantic']==read(HOME/'test/check187.json')['semantic']
    assert crc['starts']==teacher['keys']==651034 and crc['episodes']==2981 and crc['dry']is False
    assert crc['added_draws']==formal['hits']==118190
    rows=read(D/'verified_issued.json'); shards=read(h/'pi185/delta_checksums.json')
    assert len(shards)==len(rows['items'])==58
    flags=[]
    for r,shard,admit in zip(rows['items'],shards,formal['records']):
        assert r['key']==shard['key']==admit['key'] and r['checked_rgb']==admit['starts']==shard['stop']-shard['first']
        assert shard['first']==admit['physical']
        flags.append(dict(**admit,cam_digest=r['sha256'],teacher_digest=shard['sha256'],camera_bytes=r['bytes'],
                          control=r['control'],encoded=r['action_hash'],drift=r['drift']))
    moments=[]
    for wave in sorted(D.glob('cameras-*')):
        samples=[json.loads(l)for l in(wave/'resources.jsonl').read_text().splitlines()]
        moments.append(dict(begin=samples[0]['time'],last=samples[-1]['time'],samples=len(samples),
            claims=len((wave/'claimed').read_text().splitlines()),peak_mib=[max(s['gpu'][i][1]for s in samples)for i in (0,1)],
            mean_utilization=[round(sum(s['gpu'][i][2]for s in samples)/len(samples),2)for i in (0,1)],
            minimum_available_host_gib=min(s['ram']for s in samples),minimum_free_data_gib=min(s['data']for s in samples)))
    bridge=read(D/'gpu.done')
    paper=dict(episodes=flags,verified={k:v for k,v in rows.items()if k!='items'},reader=crc,teacher=teacher,gpu=bridge,
        waves=moments,initial_handoff=read(D/'pilot.ready'),returned=read(D/'pilot.returned'),
        draws={k:v for k,v in formal.items()if k!='records'},seconds_utc=time.time())
    save(h/'verified187.json',paper)
    print('complete',len(flags),formal['hits'],formal['count_distinct'],flush=True)
if __name__=='__main__':
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    if sys.argv[1]=='rehearsal':
        audit=exposure(HOME/'test')
        save(D/'draw_audit.json',audit)
        print({k:v for k,v in audit.items()if k not in ('records','digests')})
    else:full()