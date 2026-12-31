"""Limited validation panel. Isolate the 50k protocol and change treatment only in this directory."""
import sys,os,time,json,types,subprocess,traceback
from pathlib import Path
W=Path(__file__).resolve().parent
R=W.parent/'work187'
sys.path.insert(0,str(R))
def replaces(src,a,b):
    assert src.count(a)==1,a
    return src.replace(a,b)
def budget(step,limit,used,version=1,total=18):
    reserve=(limit-step-1)//160
    left=total-(used-version+1)-reserve
    assert 1<=version<=min(6,left)
    return dict(block_max=6,episode_max=total,block_call=version,episode_call=used+1,
        remaining_here=min(6,left)-version,remaining_total=total-used-1,reserved_future=reserve)
def driver():
    v=types.ModuleType('review10driver')
    loc=R.parents[1]/'handoff182/astra187'
    sys.path.insert(1,str(loc))
    v.__file__=str(loc/'review10driver.py')
    assert (loc/'packets').is_dir()
    src=Path(v.__file__).read_text()
    src=replaces(src,'from reviewlimit187 import budget,feedback','from reviewlimit187 import feedback')
    src=replaces(src,'len(history)<10 and version<=3','len(history)<18 and version<=6')
    src=replaces(src,'            seen=[]','            seen=[];snapshot=(act.copy(),channel)')
    src=replaces(src,"                adjusted=[]","""                if ans.get('original'):
                    assert ans['decision']=='accept'
                    act,channel=snapshot
                adjusted=[]""")
    src=replaces(src,"                data['panel_revision']=revision","                data['panel_revision']=revision;data['kind']='contact188'")
    src=replaces(src,"                    act,channel=snapshot","                    act,channel=snapshot;changes=[]")
    src=replaces(src,"            seen=[];snapshot=(act.copy(),channel)","""            seen=[];snapshot=(act.copy(),channel)
            if call==1:
                saved_observation=packed
                saved_req=req
                saved_act=act.copy()""")
    src=replaces(src,"    finally:rt.close(ep)","""        try:
            from focus188 import check as examine
            examine(client,saved_observation,saved_req,out,saved_act)
        except Exception:
            traceback.print_exc()
    finally:rt.close(ep)""")
    exec(compile(src,'contact188-driver','exec'),vars(v))
    v.budget=budget
    sys.modules[v.__name__]=v
def cohort(a):
    rows=a.w.read(a.H/'pi187/mid50/paired-report.json')['rows']
    return [f'{i}-{s}-pi'for i,s,p,f,astra,*_ in rows if (p!=astra or (f and not astra) or (i,s)==(1,70))]
def check(rows,rev):
    from receipt187 import used
    assert len(rows)==32
    for r in rows:
        assert r['revision']==rev and 1<=r['calls']==len(r['history'])<=18 and r['settle']==0
        for j,h in enumerate(r['history']):
            assert h['budget']==budget(h['start'],[700,800,700,800,500][r['t']],j,h['version'])
    return dict(protocol='contact188-6-18',wins=sum(r['success']for r in rows),usage=used(rows))
def run():
    # Run only after a clean two-card handoff. The pinned checkpoint is read-only.
    import suite187 as a
    driver()
    a.SPOOL=a.V/'pure188'
    a.__file__=str(Path(__file__).resolve())
    a.manifest=lambda:cohort(a)
    a.verify=check
    from idle188 import idle
    a.w.idle=idle
    if sys.argv[1]=='client':
        a.resident(Path(sys.argv[2]),int(sys.argv[3]))
        sys.stdout.flush();sys.stderr.flush();os._exit(0)
    assert len(cohort(a))==32
    root=a.H/'pi187/mid50'
    ck=root/'pinned/global_step_50000'
    rev=a.w.revision(ck)
    assert rev==a.w.read(root/'pinned.json')['sha256']
    out=a.U/'contact188-6-18'
    out.mkdir(exist_ok=True)
    a.w.save(out/'model187.json',dict(ck=50000,sha256=rev,protocol='contact188-6-18'))
    a.w.save(out/'keys.json',cohort(a))
    if sys.argv[1]=='check':
        print('ready',len(cohort(a)),a.SPOOL,a.launch.online(a.SPOOL,('pi',)),rev)
        return
    assert sys.argv[1]=='run'
    gate=a.w.read(a.H/'recover188/dispatch.json')
    assert gate['phase']=='photos_and_teacher' and (a.H/'recover188/gpu.done').is_file()
    if (out/'done.json').exists():return
    a.need_reviewer(out)
    from midwatch187 import F,Q,save,read
    state=dict(read(F/'foreground.json'),name='pi188_contact32',phase='eval',time=time.time())
    save(F/'foreground.json',state)
    save(Q,dict(read(Q),**state,stage='gar188_contact32'))
    res=a.review(ck,rev,out)
    a.w.save(out/'done.json',res)
    print(res,flush=True)
if __name__=='__main__':run()
