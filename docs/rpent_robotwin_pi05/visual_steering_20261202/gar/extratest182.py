"""Simulated disk pressure only. No removals from any real directory."""
import tempfile,os,json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import extra182 as e
s=e.s
G=e.G
def test(rows,owner):
    for label,n in (('home',10),('data',8)):
        rr=e.available(rows,label)
        assert len(rr)==n
        print('eligible',label,len(rr),sum(len(r['files'])for r in rr),sum(r['size'] for r in rr)/G)
    assert e.current(owner)
    with patch.object(e.shutil,'disk_usage',return_value=SimpleNamespace(free=120*G)):
        assert e.request(owner) is None
    assert not e.same(dict(rows[0],size=0))
    with patch.object(Path,'unlink',autospec=True) as fake:
        row=rows[0]
        assert not e.extra_release(row,lambda:False) and not fake.called
        with patch.object(s,'busy',return_value={row['root']}):
            assert not e.extra_release(row,lambda:True) and not fake.called
        assert e.extra_release(row,lambda:True)
        assert sorted(str(c.args[0])for c in fake.call_args_list)==sorted(str(Path(row['root'])/r) for r in row['files'])
    print('PASS real owner, changed identity, busy, cancelled and exact files')
    with tempfile.TemporaryDirectory()as d:
        p=Path(d);job=p/'learner';job.mkdir()
        free=SimpleNamespace(free=0)
        removed=[]
        def simulate(r,still):
            assert still()
            free.free+=r['size']
            removed.append(r);return True
        def allow(rows,label):return [r for r in rows if r['label']==label]
        with patch.object(e,'A',p),patch.object(e,'LOG',p/'test'),patch.object(s,'choices',return_value=[]),patch.object(e,'available',allow),patch.object(e,'extra_release',simulate),patch.object(e.shutil,'disk_usage',return_value=free),patch.object(s,'release',side_effect=AssertionError('unexpected primary call')):
            for lab,need,floor in [('data',23,22),('home',1,0),('data',9,8)]:
                key=('joint',lab,need*G,1,400)
                with patch.object(e,'request',return_value=key):
                    free.free=floor*G;removed.clear()
                    with patch.object(s,'choices',return_value=[({'size':3*G},None)]):
                        e.service(owner,key,rows)
                        assert not removed
                    e.service(owner,key,rows)
                    assert removed and all(v['label']==lab for v in removed)
                    assert all(v['size']<3*G for v in removed) and free.free>=need*G
                    n=len(removed);e.service(owner,key,rows)
                    assert len(removed)==n
                    print(lab,'simulated',floor,'to',round(free.free/G,3),'groups',n)
            key=('joint','data',23*G,1,0);removed.clear();free.free=0
            with patch.object(e,'request',return_value=key):
                e.service(owner,key,rows)
            assert not removed
            with patch.object(e,'request',return_value=None):
                e.service(owner,key,rows)
            assert not removed
    print('PASS insufficient room, changed owner, small files first, no overrun')
def checks(owner):
    current=s.read(s.S/'queue.json')
    fg=s.read(e.A/'foreground.json')
    pid=int((e.A/'learn_joint.pid').read_text())
    assert pid==current['pid']
    q=dict(current,mode='joint',pid=pid,stage='gar182_resource_wait',need=1)
    originals=s.read
    def mock(f):
        if f==s.S/'queue.json':return q
        if f.name=='train143-0.json':return {'step':q['at']+400}
        return originals(f)
    free=SimpleNamespace(free=0)
    with patch.object(e.shutil,'disk_usage',return_value=free),patch.object(s,'read',mock):
        assert e.request(owner)[:3]==('joint','data',23*G)
        q['stage']='gar182_train';q['to']=q['at']+6500;q['time']=1
        assert e.request(owner)[:3]==('joint','data',9*G)
        q['stage']='gar182_failure';q['time']=e.time.time()
        q['error']='No space left on device: /tmp/foo'
        assert e.request(owner) is None
        q['error']='No space left on device: '+str(s.HOME)+'/test'
        assert e.request(owner)[:3]==('joint','home',G)
        q['stage']='gar182_score_joint'
        assert e.request(owner) is None
        q['stage']='gar182_train';q['pid']=-1
        assert e.request(owner) is None
    print('PASS before save, segment entry, actual home error only, no eval or other job')
if __name__=='__main__':
    import sys
    pid=int((e.A/'run182.pid').read_text())
    pair=(pid,e.stage_pid(pid))
    test(e.load(sys.argv[1]),pair)
    checks(pair)
