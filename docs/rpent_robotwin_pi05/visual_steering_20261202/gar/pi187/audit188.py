"""No models or API. Exercise the production dispatch with archived results and fake transport."""
from pathlib import Path
import tempfile,time,sys,os
from unittest.mock import patch
import suite187 as a
import mid100 as m
def offline_trace():
    events=[]
    def run(n,ck,local_only=False):
        events.append(('local' if local_only else 'review',n))
        return local_only or 'back' in events
    def wait():events.append('back')
    a.drain(2,125000,lambda:True,run,wait)
    a.drain(3,125000,lambda:True,run,wait)
    assert events==[('review',2),('review',2),('local',3),'back',('review',2),('review',3)]
    return events
def midterm():
    events=[]
    with tempfile.TemporaryDirectory()as tmp:
        root=Path(tmp)
        with patch.object(a,'SPOOL',root),patch.object(a,'manifest',return_value=['0-53-pi']):
            a.w.save(root/'keys.json',['0-53-pi'])
            try:a.review(None,None,root)
            except a.ReviewerOffline:events.append('defer')
            else:raise AssertionError
            assert (root/'standby.json').exists()
            pulse=root/'pc-pi';pulse.touch()
            a.need_reviewer(root)
            os.utime(pulse,(1,1))
            try:a.need_reviewer(root)
            except a.ReviewerOffline:events.append('disconnect')
            else:raise AssertionError
            pulse.touch()
            a.need_reviewer(root)
            events.append('reconnect')
    out=a.U/'ten-mid-gar187-five-50000'
    rev=a.w.read(out/'model187.json')['sha256']
    with patch.object(a,'server',side_effect=AssertionError),patch.object(a,'need_reviewer',side_effect=AssertionError):
        report=a.review(None,rev,out)
        assert report['all']==a.w.read(out/'usage.json')['all']
        events.append('240 retained')
    return events
def replay():
    m.configure()
    old=m.panel
    src=a.H/'pi187/mid50'
    rev=a.w.read(src/'pinned.json')['sha256']
    assert a.w.revision(src/'pinned/global_step_50000')==rev
    with patch.multiple(old,REG=src/'reaction',AUTO=src/'autonomous',STYLE=src/'styles',OUT=a.U/'ten-mid-gar187-five-50000'):
        assert m.panel.verify(rev)==a.w.read(src/'three.json')
    print('readback 864 results, pinned hash OK')
if __name__=='__main__':
    print(offline_trace(),midterm())
    replay()
