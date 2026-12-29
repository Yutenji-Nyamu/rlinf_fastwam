"""Check the admitted recovery suffix against real images, state, command and terminal metadata."""
from poolplus186 import *
import pyarrow as pa
from PIL import Image


def inspect_row(row,frames=None,windows=None,first=None,source='registered'):
    d=Path(row['folder'])
    assert row['success'] and row['stable'] and row['drift']<1e-5
    n,cut=row['n'],row['cut']
    count=n-cut
    assert n==row['frames']==row['stop'] and row['starts']==list(range(cut,n)) and count>0
    t=np.asarray([cut,cut+count//2,n-1])
    off=np.load(d/'offsets.npy')
    views=np.load(d/'views.npy')
    assert len(off)==n+1 and len(views)==n and off[0]==0 and np.all(np.diff(off)>0)
    assert off[-1]==row['bytes']==(d/'rgb.zst').stat().st_size
    with np.load(d/'execution.npz')as z:
        cmd=z['act'];q=z['q'];used=len(z['ee'])
        assert q.shape==(n+1,14) and cmd.shape==(n,14) and np.array_equal(q,np.load(d/'q.npy'))
        assert z['robot'].shape[0]==n+1 and z['extrinsic'].shape[0]==n
        assert np.array_equal(cmd[cut:],z['suffix'][cut-used:])
        assert hashlib.sha256(cmd.tobytes()).hexdigest()==row['control']
        assert hashlib.sha256(cmd[cut:].tobytes()).hexdigest()==row['suffix']
        if row['control_space']=='ee_then_qpos':
            assert used==cut and np.array_equal(q[1:cut+1],cmd[:cut])
        else:
            assert row['control_space']=='qpos' and used==0
    if frames is not None:
        from xdata import FK,resize
        from xmodel import encode
        assert source in ('registered','issued')
        idx=np.arange(first,first+count)
        assert np.array_equal(frames.lookup[idx,1],np.arange(cut,n))
        phy=windows.starts[idx]
        assert np.array_equal(phy,frames.lookup[idx,3]) and np.all(np.diff(phy)==1)
        assert np.array_equal(windows.length[idx],np.minimum(160,n-np.arange(cut,n)))
        fk=FK()
        assert np.array_equal(windows.state[idx],encode(fk.ee(q[cut:n])))
        target=(cmd[cut:n]if source=='issued'else q[cut+1:n+1])
        assert np.array_equal(windows.action[phy],encode(fk.ee(target)))
        jaws=(1.-target[:,[6,13]].astype(np.float64).clip(0,1)).astype(np.float32)
        assert np.array_equal(windows.action[phy][:,[9,19]],jaws)
        assert np.array_equal(windows.action[phy[-1]],encode(fk.ee(cmd[n-1] if source=='issued' else q[n])))
    with (d/'rgb.zst').open('rb')as f:
        for step in t:
            f.seek(int(off[step]))
            data=f.read(int(off[step+1]-off[step]))
            image=pa.decompress(data,decompressed_size=3*240*320*3,codec='zstd')
            assert hashlib.blake2b(image,digest_size=16).digest()==views[step].tobytes()
            if frames is not None:
                rgb=np.frombuffer(image,dtype=np.uint8).reshape(3,240,320,3)
                resized=np.stack([resize(Image.fromarray(view)) for view in rgb])
                assert np.array_equal(resized,frames[first+step-cut][0])
    return dict(key=row['key'],cut=cut,final=n-1,steps=count,terminal_q=n,
        terminal_cmd=n-1,frames=n,stable=row['stable'],checked_rgb=t.tolist())


if __name__=='__main__':
    if sys.argv[1]=='partial':
        data=read(DATA/('pool.json' if (DATA/'pool.json').exists() else 'partial.json'))
        results=[inspect_row(r)for r in data['items']]
    else:
        name=sys.argv[1]
        home,_=dirs(name)
        os.environ['X186_POOLSET']=name
        from xdata import Windows,Frames
        w,src=Windows(),Frames()
        source=read(home/'x186/prepared.json').get('new_action_source','registered')
        rows=read(home/'effective.json' if name=='full' else DATA/'seed.json')['items']
        added=read(home/'admitted.json')
        assert len(rows)==len(added)
        results=[inspect_row(r,src,w,a['start'],source)for r,a in zip(rows,added)]
    print(dict(count=len(results),anchors=sum(len(r['checked_rgb'])for r in results),all_stable=all(r['stable']for r in results)))
