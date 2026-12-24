"""Test resume control with an isolated queue and real read-only cache identities."""
import tempfile, contextlib, os, sys
from pathlib import Path
from unittest.mock import patch
from hold166 import read,write,Z,W,borrow,keep
import rescue166 as r

def check():
    pid=read(Z/'saved.json')['controller']
    live=W/'active'/f"32-{read(W/'running.json')['part']}"
    x=read(live/'lease.json')
    assert keep(18000,33500,300) and not keep(33000,33500,300) and not keep(18000,33500,80)
    assert r.ready(pid) and not r.failure()
    for s in ('CUDA out of memory', 'Ray OutOfMemoryError', 'Cannot allocate memory', 'OOM-kill'):
        assert r.memory_error(s)
    for s in ('permission denied','no space left on device','bad sample','GPU timeout'):
        assert not r.memory_error(s)
    with tempfile.TemporaryDirectory()as root,contextlib.ExitStack()as stack:
        t=Path(root)
        stack.enter_context(patch.object(r,'R',t))
        write(t/'map.json',read(live/'map.json'))
        with borrow(x,live) as copy:
            write(t/'hold.json',dict(held=True,source=pid,lease=copy))
            with r.cache(pid,t)as b:
                assert b['index'][1:]==x['index'][1:] and read(t/'claimed.json')['reused']
                assert read(t/'lease.json')['data'][1:]==x['data'][1:]
        @contextlib.contextmanager
        def replacement(folder):
            assert folder==t
            yield 'cold'
        with patch.object(r,'original_lease',replacement),patch.object(r,'memory',return_value={'MemAvailable':820}):
            with r.cache(pid,t)as invalid:
                assert invalid=='cold' and not read(t/'claimed.json')['reused']
            write(t/'hold.json',dict(held=False))
            with patch.object(r,'memory',side_effect=[{'MemAvailable':50},{'MemAvailable':60},{'MemAvailable':800}]),patch.object(r.time,'sleep')as wait:
                with r.cache(pid,t)as cold:assert cold=='cold'
                wait.assert_called_once_with(20)
        j=t/'test'
        a=j/'checkpoints/global_step_500'
        for path in ('model_state_dict/full_weights.pt','local_shard_checkpoint/checkpoint_rank_0.pt','local_shard_checkpoint/checkpoint_rank_1.pt'):
            f=a/'actor'/path
            f.parent.mkdir(parents=True,exist_ok=True)
            with f.open('xb')as s:s.truncate(1000001)
        write(a/'size_policy.json',dict(step=500))
        write(a/'size_complete.json',dict(step=500,stage='test'))
        write(j/'retention118.json',dict(latest=500,full=[500]))
        write(j/'checkpoint-loss-history.json',{'500':0.01})
        assert r.verified(j)==500
        with f.open('wb')as s:s.write(b'partial')
        try:r.verified(j)
        except ValueError:pass
        else:raise AssertionError('partial accepted')
        stack.enter_context(patch.object(r.job,'J',j))
        stack.enter_context(patch.object(r,'W',t))
        stack.enter_context(patch.object(r,'Z',t))
        (j/'launches/test').mkdir(parents=True)
        write(t/'running.json',dict(time=0))
        write(t/'159-error.json',dict(error='worker failed'))
        log=j/'launches/test/driver.log'
        log.write_text('timeout')
        assert not r.failure()
        log.write_text('Worker exited due to memory pressure')
        assert r.failure()
    print('OK: cache handoff, stale reference, memory wait, boundaries, partial shard, memory-only filter',flush=True)

if __name__=='__main__':check()
