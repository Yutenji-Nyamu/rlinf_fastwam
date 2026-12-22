"""Build independent evaluation entry and optional sampler from the preserved 143 files."""
from pathlib import Path
import sys,shutil
here=Path(__file__).resolve().parent
def replace(src,a,b):
    if src.count(a)!=1:raise ValueError(a)
    return src.replace(a,b)
def build(base):
    src=base/'eval143';dst=base/'eval148'
    assert src.is_dir() and not dst.is_symlink()
    dst.mkdir(exist_ok=True)
    for p in src.iterdir():
        if p.is_file() and p.suffix in ('.json','.py','.npz'):
            shutil.copyfile(p,dst/p.name)
    shutil.copyfile(here/'verify148.py',dst/'verify148.py')
    def swap(name,pairs):
        f=dst/name
        s=f.read_text()
        for a,b in pairs:s=replace(s,a,b)
        compile(s,name,'exec')
        f.write_text(s)
    swap('react_eval142.py',[('from react_eval142 import Controller','from verify148 import Controller')])
    swap('reactive142.py',[
        ('def _query(self,proposal):','def _query(self,proposal,inspect_only=False):'),
        ('msg=dict(reset=fresh','msg=dict(inspect_only=inspect_only,reset=fresh'),
        ('def plan(self,past,xyz,proposal):','def plan(self,past,xyz,proposal,force=False):'),
        ('row=route(np.asarray(self.history),proposal,preview,simulate)','row=route(np.asarray(self.history),proposal,preview,simulate,force=force)'),
        ('''                answer=engine.plan(np.asarray(item['past'],float).reshape(-1,14),
                                   np.asarray(item['xyz'],float),np.asarray(item['proposal'],float))''',
         '''                from verify148 import simulate
                past=np.asarray(item['past'],float).reshape(-1,14)
                xyz=np.asarray(item['xyz'],float)
                proposal=np.asarray(item['proposal'],float)
                mode=item.get('inspect_only')
                if mode=='observed':
                    engine.start(past,xyz)
                    w=engine.history[-1]
                    rise=w[2]-engine.history[0][2]
                    answer=dict(lifted=bool(w[17]==3 and rise>=.08),on_table=bool(abs(rise)<.025),contact=int(w[17]))
                elif mode=='retry':answer=engine.plan(past,xyz,proposal,force=True)
                elif mode:answer=simulate(engine,past,xyz,proposal)
                else:answer=engine.plan(past,xyz,proposal)''')])
    swap('route141_all_policy.py',[
        ('def route(history,proposal,preview,simulate):','def route(history,proposal,preview,simulate,force=False):'),
        ('    if not alarm:return dict(route=', '''    from verify148 import early
    alert=early(history,states)
    if alert and (not alarm or alert['cut']<alarm['cut']):alarm=alert
    if force:alarm=dict(reason='not_lifted',first=t,cut=t,route='regrasp')
    if not alarm:return dict(route=''')])
    swap('matrix142.py',[
        ('    counts=Counter()','    extra=0\n    counts=Counter()'),
        ("            phase=reaction['outcome']","            phase=reaction['outcome']\n            extra+=reaction['extra_calls']\n            assert reaction['executed_goals']==chunk['gar']['goals']"),
        ("sent==calls+counts['regenerated']","sent==calls+extra")])
    return dst
if __name__=='__main__':print(build(here.parent).name)
