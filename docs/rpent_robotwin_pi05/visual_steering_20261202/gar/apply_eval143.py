"""Compose the 143-only evaluation. Original 142 planner and recorded controls stay available."""
from pathlib import Path
import os,sys

HERE=Path(__file__).resolve().parent


def build(src,dst,helpers):
    def replace(name,pairs):
        text=(src/name).read_text()
        for old,new in pairs:
            if text.count(old)!=1:raise ValueError((name,old))
            text=text.replace(old,new)
        put(name,text)
    def put(name,text):
        compile(text,name,'exec')
        stage=(dst/name).with_suffix('.stage')
        stage.write_text(text)
        stage.replace(dst/name)
    # Import only the original 2 mm predicate. Measurement scripts need unrelated offline dependencies.
    pred=(helpers/'route141_width.py').read_text()
    pred=pred[pred.index('def too_wide('):pred.index('def opening(')]
    guard=(helpers/'width141_guard.py').read_text()
    put('width141_guard.py',guard.replace('from route141_width import too_wide',pred))
    put('guard143.py',(helpers/'guard143.py').read_text())
    replace('eval142_test.py',[("=='gar142-one'","=='gar143-one'")])
    replace('route141_all_early.py',[
        ('def earlier(origin,window,hold_mm=None):','def earlier(origin,window,hold_mm=None,*,first=200):'),
        ('cut=200+int(cut),first=200','cut=first+int(cut),first=first')])
    replace('route141_all_policy.py',[
        ('elif t==200:', '''elif len(states)==50 and np.any((window[:,2]-history[0,2]>.08)
                                              & (history[0,4]-window[:,4]>=.125) & (window[:,12]<.5)):'''),
        ('alarm=earlier(history[0],r,mm)','alarm=earlier(history[0],r,mm,first=t)')])
    replace('reactive142.py',[
        ('        err=self.start(past,xyz)','''        err=self.start(past,xyz)
        if t==0:
            from vision110 import finger_joints
            empty=finger_joints(self.ep.task.robot)'''),
        ("        if row['route'] in ('continue','review'):",'''        if t==0 and row['route']=='continue' and len(self.history)==51:
            from guard143 import reaxis
            alternative=reaxis(self,empty,proposal[-1],row)
            if alternative:return alternative
        if row['route'] in ('continue','review'):''')])


if __name__=='__main__':
    assert HERE.name=='queue143'
    build(HERE.parent/'eval142',HERE.parent/sys.argv[1],HERE)
