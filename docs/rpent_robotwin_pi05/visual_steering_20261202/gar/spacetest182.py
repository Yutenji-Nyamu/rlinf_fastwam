"""No destructive test on an actual cache. Real manifest gets read-only identity validation."""
import os,json,tempfile,hashlib
from types import SimpleNamespace as N
from unittest.mock import patch
from contextlib import ExitStack
from pathlib import Path
import space182 as s

def tests():
    buf=s.LIST.read_bytes()
    assert hashlib.sha256(buf).hexdigest()==s.REVIEW
    assert not s.authorized('joint')and not s.authorized('single')
    rows=json.loads(buf)
    assert not s.home_error(f'{s.HOME}/code.py:12\nNo space left on device')
    assert not s.home_error('No space left on device: /tmp/x')
    homefull=f'[Errno 28] No space left on device: {s.HOME}/.cache/test'
    assert s.home_error(homefull)
    for lab in ('data','home'):
        group=[r for r in rows if r['label']==lab]
        print('reviewed',lab,len(group),sum(len(g['files'])for g in group),
              round(sum(g['size']for g in group)/s.GIB,3),'available',len(s.choices(lab)))
    with tempfile.TemporaryDirectory()as td,ExitStack()as ctx:
        b=Path(td);a=b/'five';a.mkdir();p=b/'multi181';p.mkdir();(p/'pause').touch()
        def write(path,**kw):path.write_text(json.dumps(kw))
        for k,v in dict(A=a,S=b,LEDGER=a/'test.jsonl').items():
            ctx.enter_context(patch.object(s,k,v))
        write(a/'priority.json',schedule=['200000','100000'])
        write(a/'foreground.json',name='learn_joint',pid=os.getpid(),entry='train182.py')
        (a/'run182.pid').write_text(str(os.getpid()))
        (a/'learn_joint.pid').write_text('1')
        (a/'learn_single.pid').write_text('2')
        def owner(stage='failure'):
            write(b/'queue.json',order=['200000','100000'],stage='gar182_'+stage,mode='joint',cards=[5,6],pid=1)
        owner()
        assert s.authorized('joint')and not s.authorized('single')
        x=N(free=140*s.GIB)
        ctx.enter_context(patch.object(s.shutil,'disk_usage',lambda _:x))
        with patch.object(s,'choices',side_effect=AssertionError('normal startup touched cache')):
            assert s.room('joint','data')and not s.LEDGER.exists()
        x.free=22*s.GIB
        for k in ('hold.train','hold.pipeline','pause'):
            file=a/k;file.touch();assert not s.room('joint','data');file.unlink()
        owner('score_joint')
        assert not s.room('joint','data');owner()
        with patch.object(s,'REVIEW','changed'):
            assert not s.room('joint','data')
        # From here there is no file deletion. Free bytes increase in a simulated disk.
        released=[]
        def fake(row,_):
            released.append(row['label'])
            x.free+=row['size'];return True
        ctx.enter_context(patch.object(s,'release',fake))
        ctx.enter_context(patch.object(s,'choices',lambda lab:[(r,None)for r in rows if r['label']==lab]))
        assert not s.room('joint','home',homefull.replace('No space left on device','Quota'))
        assert s.room('joint','data') and x.free>=s.MIN_DATA
        print('data shortage 1 GiB',len(released),'groups',round(x.free/s.GIB,3),'free')
        assert len(released)==1 or x.free-s.MIN_DATA<=max(r['size']for r in rows if r['label']=='data')
        assert s.room('joint','home',homefull)
        assert 'home'not in released
        x.free=8*s.GIB;released.clear()
        write(a/'train143-0.json',step=300)
        assert s.before_save('joint',a,None)is None and not released
        write(a/'train143-0.json',step=400)
        assert s.before_save('joint',a,None)==400 and x.free>=s.SAVE_FREE
        assert x.free<10*s.GIB and set(released)=={'data'}
        print('before 500',len(released),'groups',round(x.free/s.GIB,3),'free')
        assert s.before_save('joint',a,400)==400
        x.free=0;released.clear()
        assert not s.room('joint','data')and not released
        assert not s.room('joint','home')and not released
        assert s.room('joint','home',homefull)and released==['home']
        print('home shortage 1 GiB',len(released),'group',round(x.free/s.GIB,3),'free')
    print('PASS storage policy')

def isolation():
    # Run against local temporary fixtures. A mocked unlink records the exact attempted filenames.
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)/'GLCache';root.mkdir()
        paths=[root/name for name in ('a.toc','a.bin')]
        for file in paths:file.write_bytes(b'original')
        with patch.object(s,'S',root.parent),patch.object(Path,'unlink',autospec=True)as op:
            row=s.inspect('data',root,None)
            with paths[0].open('rb')as f:
                assert not s.release(row,None) and not op.called
            assert s.release(row,None)
            assert sorted(c.args[0] for c in op.call_args_list)==sorted(paths)
            op.reset_mock()
            paths[0].write_bytes(b'changed')
            assert not s.release(row,None) and not op.called
            (root/'unlisted').write_bytes(b'keep')
            try:s.release(row,None)
            except ValueError:pass
            else:raise AssertionError('foreign file')
            assert not op.called and all(p.exists()for p in paths)
    print('PASS open, listed, altered, unexpected')

def invoke():
    import train182 as t
    with tempfile.TemporaryDirectory()as name,ExitStack()as ctx:
        root=Path(name)
        class Process:
            returncode=0
            count=0
            def __init__(self,*args,**kw):
                assert kw['env']['CUDA_VISIBLE_DEVICES']=='5,6'
                assert args[0][-1]=='run'
            def __enter__(self):return self
            def __exit__(self,*a):pass
            def wait(self,timeout):
                self.count+=1
                if self.count==1:raise t.subprocess.TimeoutExpired('run',timeout)
                return 0
        for k,v in dict(JOBS=root,idle=lambda:None,env=lambda h:{}).items():
            ctx.enter_context(patch.object(t,k,v))
        ctx.enter_context(patch.object(t.subprocess,'Popen',Process))
        with patch.object(s,'before_save',return_value=400)as check:
            for mode,folder in [('joint','gar182-five'),('single','gar182-drawer')]:
                assert t.launch(root/f'train182-{mode}-32-12','run')>=0
                check.assert_called_once_with(mode,root/folder,None)
                check.reset_mock()
    print('PASS 2 formal entries')

if __name__=='__main__':
    tests();isolation();invoke()
