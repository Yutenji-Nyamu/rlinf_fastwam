"""Index already recorded, identical complete episodes without replaying the very same commands."""
from pathlib import Path
import json,sys,os,time,shutil,hashlib
import numpy as np
from switch155 import M,G,B,read,write
from plan158 import D,F,commands,digest
from recovery159 import commands as recovery
from pilot164 import owner,H

def busy():
    pid=read(G/'handoff163/saved.json')['controller']
    keys=set()
    for f in Path('/proc',str(pid),'task').glob('*/children'):
        try:child=f.read_text().split()
        except FileNotFoundError:continue
        for c in child:
            try:a=Path('/proc',c,'cmdline').read_bytes().split(b'\0')
            except FileNotFoundError:continue
            if b'shoot' in a and any(os.fsencode(M/i)in a for i in ('dense158.py','capture159.py')):
                keys.update(r['key']for r in json.loads(a[a.index(b'shoot')+1]))
    return keys

def reuse(r,src,save):
    assert (r['seed'],r['control'],r['n'])==(src['seed'],src['control'],src['n'])
    root=D/src['key'];d=D/r['key']
    receipt=read(root/'pass.json')
    assert receipt['success'] and receipt['settled'] and receipt['control']==r['control']
    files=('rgb.npy','q.npy','execution.npz')
    assert all(digest(root/k)==receipt['sha'][k] for k in files)
    rgb=np.load(root/'rgb.npy',mmap_mode='r')
    q=np.load(root/'q.npy')
    assert rgb.shape==(r['n'],3,240,320,3) and q.shape==(r['n']+1,14)
    with np.load(root/'execution.npz')as z:
        cmds=z['commands'];new=(recovery if r['style']=='recovery' else commands)(r)
        assert cmds.shape==new.shape and cmds.dtype==new.dtype and cmds.tobytes()==new.tobytes()
        assert hashlib.sha256(cmds.tobytes()).hexdigest()==r['control']
    expected=np.load(D/'state'/(r['key']+'.npy'))
    if r['style']=='follow':
        assert np.array_equal(q,expected)
        t=r['anchor']
        with np.load(F/(r['group']+'.npz')) as z:
            assert np.array_equal(q[t],z['state'])
            if r['branch']==.5:assert np.array_equal(q,np.load(M/'interval157'/(r['group']+'-0.5.npy')))
            else:
                target=z['actions'][int(r['branch'])]
                assert np.array_equal(q[t+1:t+1+len(target)],target)
            match=np.array_equal(rgb[t],z['rgb'])
    elif r['style']=='recovery' and not r.get('legacy'):
        assert np.allclose(q,expected,rtol=0,atol=1e-5)
        with np.load(M/'frames152'/(r['key']+'.npz'))as z:match=np.array_equal(rgb[r['cut']:],z['rgb'])
    else:return
    if not match:return
    note=dict(source=src['key'],target=r['key'],n=r['n'],control=r['control'])
    if save:
        owner()
        if r['key'] in busy() or (d/'pass.json').exists():return
        d.mkdir(exist_ok=True)
        assert d.resolve()==d
        begin=time.time()
        for name in files:
            f=d/(name+'.copy164')
            assert not f.exists() and not f.is_symlink()
            shutil.copyfile(root/name,f)
            assert digest(f)==receipt['sha'][name]
        assert r['key']not in busy() and not (d/'pass.json').exists()
        for name in files:(d/(name+'.copy164')).replace(d/name)
        write(d/'pass.json',dict(receipt,old_pixels=True,setup=0.,seconds=round(time.time()-begin,4),
            identical_episode_from=src['key'],original_seconds=receipt['seconds']))
    return note

def main():
    owner()
    rows=read(D/'manifest159.json')
    by_cmd={(r['seed'],r['control'],r['n']):r for r in rows if (D/r['key']/'pass.json').exists()}
    running=busy()
    assert 1<=len(running)<=32
    print('active batch',len(running),flush=True)
    hits=[]
    for r in rows:
        if r['key']in running or (D/r['key']/'pass.json').exists():continue
        src=by_cmd.get((r['seed'],r['control'],r['n']))
        if src:
            item=reuse(r,src,sys.argv[1]=='start')
            if item:hits.append(item)
    print('same complete trajectories',len(hits),sum(r['n']for r in hits),flush=True)
    if sys.argv[1]=='start':
        write(H/'identical.json',dict(time=time.time(),hits=hits))
if __name__=='__main__':main()
