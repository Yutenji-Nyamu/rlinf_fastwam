"""Exercise pressure and protection paths in a disposable directory, never on the live list."""
import contextlib
import signal
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import relief198 as a
from relief198 import Path,GiB,dig,ident,put

def test():
    g=GiB
    load=dict(panel=4*g,per_native=g//4,terminal=2*g)
    budget=lambda tag,**kw:a.amount('pi187_'+tag,8*g,kw.pop('written',0),load,gate=23*g,**kw)
    assert budget('train')==9*g
    assert budget('train',written=6*g,last=True)==7*g
    assert budget('train',terminal=True)==11*g
    assert budget('wait')==23*g
    assert budget('mid150',written=g)==4*g
    assert budget('astra_native240',remaining=154)==5*g
    assert budget('astra_native240',remaining=4)==24*g
    assert budget('astra_native240')==0
    assert budget('eval')==3*g and budget('astra')==5*g and budget('other')==0
    signal.signal(signal.SIGIO,signal.SIG_IGN)
    tier=a.tier()
    with tempfile.TemporaryDirectory()as tmp,contextlib.redirect_stdout(__import__('io').StringIO()):
        root=Path(tmp).resolve()
        (root/'hold').touch()
        d=root/'snapshots';d.mkdir()
        for name in ('a.npz','b.npz','c.npz','safe.bin'):
            (d/name).write_bytes(b'123')
        k='117-raw'
        inv=root/(k+'.json')
        put(inv,{f.name:[ident(f),dig(f),0]for f in sorted(d.glob('*.npz'))})
        scope={'archives':{k:dig(inv)}}
        with patch.object(a,'O',root),patch.dict(a.TREES,{k:d}):
            assert not a.ready(scope,'data')
            a.release(k,scope,lambda:False)
            assert (d/'a.npz').exists()
            with (d/'a.npz').open('rb'):
                a.release(k,scope,lambda:True)
                assert len(list(d.glob('*.npz')))==3
            (d/'a.npz').write_bytes(b'changed')
            a.release(k,scope,lambda:(d/'b.npz').exists())
            assert not (d/'b.npz').exists() and (d/'a.npz').exists() and (d/'c.npz').exists()
            assert (d/'safe.bin').exists()
        w=root/'weights';w.mkdir()
        files=[w/n for n in tier.NAMES]
        for f in files:f.write_bytes(b'x')
        protected=root/'full_weights.pt';protected.write_bytes(b'keep')
        testgr=SimpleNamespace(FILES=files,EXPECTED=[tier.meta(f.lstat())for f in files],
           guard=lambda:None,busy=lambda:True,immutable=lambda:None,SRC=w,sync=tier.sync,exclusive=tier.exclusive)
        with patch.object(a,'TIERS',root),patch.object(a,'tier',return_value=testgr):
            a.grpo(lambda:True)
            assert all(f.exists()for f in files)
            testgr.busy=lambda:False
            a.grpo(lambda:False)
            assert all(f.exists()for f in files)
            a.grpo(lambda:True)
            assert all(not f.exists()for f in files) and protected.read_bytes()==b'keep'
    print('ok: stages, partial write, idle, busy, changed, stop on sufficient space, paired release, protected inference')

if __name__=='__main__':
    test()
