"""Read-only pi185 admission test. Write a sidecar for the additional recoveries only."""
from pathlib import Path
from collections import Counter
import os, sys, json, hashlib
import numpy as np

P=Path(__file__).resolve().parent
A=P.parent/'five182';G=P.parents[1];D=G/'handoff182/recovery185'
BASE=D.parent/'joint/dense158/manifest159.json'
sys.path[:0]=[str(G/'train182-joint-32-12'),str(A)]
read=lambda path:json.loads(path.read_bytes())

def deliver(rows, original):
    """Return admission rows in the format used by pool182. Never write to the source pool."""
    from select182 import events
    seen={x['key']for x in original}
    actions={x['control']for x in original if x.get('control')}
    extra=[]
    for source in rows:
        k=source['key']
        p=D/'frames'/k
        r=read(p/'pass.json')
        assert p.parent.resolve()==(D/'frames').resolve() and Path(r['folder'])==p
        assert r['key']==k and k not in seen and r['control'] not in actions
        assert r['stable'] and r['success'] and r['source']=='replayed' and r['style']=='recovery'
        assert source['control']==r['control'] and r['info_ok'] and r['drift']<1e-5
        n=r['n'];cut=r['cut']
        assert 0<cut<n and n==r['frames']==r['stop'] and r['starts']==list(range(cut,n))
        assert (p/'rgb.zst').stat().st_size==r['bytes']
        origin=D.parent/'joint/scores/180000'/str(r['t'])/'5'/str(r['seed'])
        with np.load(p/'execution.npz')as z, np.load(origin/'tape.npz')as before:
            assert np.array_equal(z['act'][:cut],before['commands'][:cut])
            assert np.max(abs(z['q'][:cut+1]-before['states'][:cut+1,:14]))<1e-5
            assert np.array_equal(z['q'],np.load(p/'q.npy')) and len(z['q'])==len(z['robot'])==n+1
            assert hashlib.sha256(z['act'].tobytes()).hexdigest()==r['control']
            assert [list(x)for x in events(z['q'],r['t'])]==r['events']
            assert z['extrinsic'].shape[:2]==(n,3) and z['intrinsic'].shape[0]==3
        extra.append(r);seen.add(k);actions.add(r['control'])
    return extra

def witness(rows):
    """Actual pi reader, raw timestep -> state plus 160 labels. Includes the padded last frame."""
    import train142, style_data152 as ds, torch
    torch.set_num_threads(1)
    source=ds.Sources(rows,ds.table(rows),None)
    seen=0
    for i,r in enumerate(rows):
        p=Path(r['folder']);rgb,q=source.episode(i)
        n=r['stop'];c=r['cut']
        assert len(rgb)==n and len(q)==n+1 and r['starts']==list(range(c,n))
        checks=np.load(p/'views.npy')
        for j in sorted({0,(n-c)//2,n-c-1}):
            t=c+j
            inp=source[ds.RAW+seen+j]
            assert np.array_equal(inp['observation.state'].numpy(),q[t])
            assert np.array_equal(inp['action'].numpy(),q[np.minimum(t+1+np.arange(160),n)])
            assert inp['prompt']==r['text']
            keys=('cam_high','cam_left_wrist','cam_right_wrist')
            image=np.stack([(inp['observation.images.'+a].permute(1,2,0)*255).round().numpy().astype('u1')for a in keys])
            assert hashlib.blake2b(image,digest_size=16).digest()==checks[t].tobytes()
        seen+=n-c
        rgb.close()
    assert seen==len(source)-ds.RAW
    return seen

def test(smoke):
    before=hashlib.sha256(BASE.read_bytes()).hexdigest()
    old=read(BASE)
    frozen=read(D/'frozen.json')['items']
    if smoke:
        sub=[r for r in frozen if (D/'frames'/r['key']/'pass.json').exists()]
        if not sub:
            rows=[next(r for r in old if r['t']==t and r['style']=='recovery' and r['source']=='replayed')for t in (1,2,3,4)]
        else:rows=deliver(sub,old)
    else:
        assert read(D/'done.json')['episodes']==len(frozen)
        rows=deliver(frozen,old)
    starts=witness(rows)
    result=dict(count=len(rows),starts=starts,by_task=Counter(r['task']for r in rows),original_sha256=before,
                witnesses='first/middle/last with pre-action RGB and next 160 targets',
                source='185' if rows[0]['key'].startswith('repair185-') else '182-smoke')
    assert hashlib.sha256(BASE.read_bytes()).hexdigest()==before
    if not smoke:
        assert starts==read(D/'done.json')['starts']
        # Separate list for an independently constructed pool. No mutation of live aliases.
        dst=D/'pi185-candidate.json'
        tmp=dst.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(result,items=rows),ensure_ascii=False));tmp.replace(dst)
    print(result)

if __name__=='__main__':
    if '--child' in sys.argv:
        assert not os.environ['CUDA_VISIBLE_DEVICES']
        test('--smoke'in sys.argv)
    else:
        import subprocess
        sys.path.insert(0,str(P.parent))
        from run152 import env,PY,B
        cfg=dict(env(G/'train182-joint-32-12'),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        subprocess.run([PY,'-Bu',__file__,'--child',*sys.argv[1:]],env=cfg,cwd=B,check=True)
