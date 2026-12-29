"""Re-read every candidate training start using X186's actual image loader without modifying its pool."""
import hashlib, os, sys, ast, json
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import xremedy186_pack as p
import xdata as xd
from frames182 import Pixels
from select182 import events

def audit():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    p.np=np
    d=p.DEST
    source=p.X/'xmodel.py'
    fn=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef)and n.name=='encode')
    scope=dict(np=np,Rotation=Rotation)
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(source),'exec'),scope)
    rows=p.read(d/'observed.json')['items']
    inputs=[];targets=[];lengths=[];table=[];sources=[];report=[]
    payload=d/'pack'
    work=d/('reader-'+str(len(rows)))
    work.mkdir(exist_ok=True)
    for ix,r in enumerate(rows):
        f=d/'frames'/r['key']
        control=d/'control'/r['key']
        assert f==p.Path(r['folder'])
        assert r['success'] and r['stable'] and r['spp']==32 and r['drift']<1e-5 and r['render_drift']<1e-5
        n=r['n'];cut=r['cut']
        assert n==r['frames']==r['stop'] and r['starts']==list(range(cut,n))
        assert xd.digest(f/'rgb.zst')==r['sha256']
        assert (f/'rgb.zst').stat().st_size==r['bytes']
        ctrl=p.load(control/'execution.npz');got=p.load(f/'execution.npz')
        for k in ('robot','w','after','q'):assert np.max(np.abs(ctrl[k]-got[k]))<1e-5
        for k,h in [('ee',r['prefix']),('act',r['suffix'])]:assert p.sem.digest(got[k])==h
        assert got['intrinsic'].shape==(3,3,3) and got['extrinsic'].shape==(n,3,3,4)
        assert np.isfinite(got['extrinsic']).all() and np.isfinite(got['intrinsic']).all()
        q=got['q']
        assert np.array_equal(q,np.load(f/'q.npy'))
        assert json.loads(json.dumps(events(q,r['t'])))==r['events']
        truth=scope['encode'](xd.FK().ee(q))
        label=p.load(f/'xlabels.npz')
        assert np.array_equal(label['steps'],np.arange(cut,n))
        assert np.array_equal(label['valid'],np.minimum(160,n-np.arange(cut,n)))
        assert np.array_equal(label['proprio20'],truth[cut:-1])
        assert np.array_equal(label['action20'],truth[cut+1:])
        sources.append(['replayed',str(f)])
        for j in r['starts']:table.append((ix,j,ix,len(table)))
        inputs.append(label['proprio20']);targets.append(label['action20']);lengths.append(label['valid'])
        report.append({k:r[k]for k in ('key','t','seed','branch','n','cut','original_error','drift','position_err','quat_err','projected','elapsed_s','spp','render_drift','frames','bytes','sha256','prefix','suffix','sparse_steps')})
    lookup=np.asarray(table);action=np.concatenate(targets);valid=np.concatenate(lengths)
    np.save(work/'lookup.npy',lookup)
    np.save(work/'lengths.npy',valid)
    np.save(work/'actions.npy',action)
    np.save(work/'proprio.npy',np.concatenate(inputs))
    p.save(work/'sources.json',sources);p.save(work/'prompts.json',[r['text']for r in rows])
    old=xd.old.D;xd.old.D=work
    try:reader=xd.Frames()
    finally:xd.old.D=old
    count=0
    for k,r in enumerate(rows):
        f=d/'frames'/r['key'];c=Pixels(f)
        digests=np.load(f/'views.npy')
        label=p.load(f/'xlabels.npz')
        try:
            for step in r['starts']:
                views=c[step]
                assert hashlib.blake2b(views,digest_size=16).digest()==digests[step].tobytes()
                inp,index=reader[count]
                assert index==k and reader.prompts[index]==r['text']
                assert np.array_equal(inp,np.stack([xd.resize(Image.fromarray(v))for v in views]))
                pred=action[lookup[count,3]+np.minimum(np.arange(160),valid[count]-1)]
                expected=label['action20'][np.minimum(np.arange(160)+step,r['n']-1)-r['cut']]
                assert np.array_equal(pred,expected)
                count+=1
        finally:c.close()
    reader.photos.close()
    assert count==len(lookup)
    result=dict(episodes=len(report),starts=count,frames=sum(r['frames']for r in rows),
         checked_rgb_starts=count,checked_160_step_windows=count,complete=len(report)==len(p.CASES),admitted=False,items=report)
    p.save(work/'verified.json',result)
    print(json.dumps(result,separators=(',',':')))
if __name__=='__main__':audit()
