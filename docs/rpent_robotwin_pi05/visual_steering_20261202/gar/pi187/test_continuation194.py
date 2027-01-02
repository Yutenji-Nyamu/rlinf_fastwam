"""CPU checks only. No termination signals, queue edits, training or model calls."""
from pathlib import Path
from unittest.mock import patch
import os, sys, time, subprocess
import front190 as f
import tailgate187 as tail
import signal188 as diag
import signal187 as loss

def retired():
    # Wait for an uncollected child. Its PID still exists and the lock can be acquired.
    with subprocess.Popen([sys.executable,'-c','pass']) as c:
        p=Path('/proc')/str(c.pid)
        ident=p.stat().st_ino
        os.waitid(os.P_PID,c.pid,os.WEXITED|os.WNOWAIT)
        assert p.exists() and not f.previous_live(p,ident)
    assert not f.previous_live(p,ident)
    me=Path('/proc/self').resolve()
    assert f.previous_live(me,me.stat().st_ino) and not f.previous_live(me,me.stat().st_ino+1)

def end_queue():
    pid=tail.FRONT
    fg=dict(pid=pid,name='pi187_complete',completed=True)
    q=dict(fg,stage='gar182_pi187_complete',cards=[5,6],order=['remaining eligible queue','multi181 fallback only'])
    def fake(path):
        if path==tail.Q:return q
        if path==tail.A/'foreground.json':return fg
        if path==tail.DISPATCH:return dict(state='complete',winner=200000,pid=pid)
        if path.name=='done48.json':return dict(rollouts=1680,selected=200000)
        if path.parent.name=='pure188':return dict(cases=240)
        return dict(cohort=240,protocol='budget12',sha256=path.parent.name)
    with patch.object(tail,'read',fake),patch.object(Path,'is_file',return_value=True):
        assert tail.finished()
        for k,val in [('pid',-1),('completed',False),('name','pi187_train')]:
            with patch.dict(fg,{k:val}):assert not tail.finished()
        with patch.dict(q,cards=[4,5]):assert not tail.finished()
        with patch.object(tail,'read',lambda p:dict(fake(p),protocol='budget10')):assert not tail.finished()
        with patch.object(tail,'read',lambda p:dict(fake(p),cases=84)):assert not tail.finished()

def continuation():
    v=f.verify()
    assert v[30:32]==[125000,129000] and v[36]==150000 and v[-1]==200000
    assert f.read(f.job/'recipe.json')['steps']==200000
    assert f.dk.environment('')['CUDA_VISIBLE_DEVICES']==''
    assert (f.E/'joint185/catalog.npy').is_file() and (f.E/'joint185/lengths.npy').is_file()
    assert (f.E/'joint185/draws64.npy').stat().st_size>200000*64*4
    fg=dict(phase='run',at=125000,to=129000,name='pi187_train',pid=tail.FRONT)
    assert diag.ready(fg,126000,tail.FRONT)
    assert not diag.ready(fg,125500,tail.FRONT) and not diag.ready(fg,126000,-1)
    assert not diag.ready(dict(fg,phase='fill'),126000,tail.FRONT)

if __name__=='__main__':
    retired()
    end_queue()
    continuation()
    print('exit state, queue, CPU diagnostics and 200k schedule OK')
