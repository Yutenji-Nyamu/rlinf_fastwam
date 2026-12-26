"""Non-learning audit of intervention proposals. No GPU or policy is used, no score is substituted."""
from verify182 import *
from collections import Counter
import resource
TAG=next(('-'+tag for tag in ('sites','final','distance','settle') if '--'+tag in sys.argv),'')

def cases(t):
    for i in range(50):
        folder=root(t,i)
        if read(folder/'test.json')['stable']and read(folder/'test.json')['success']:yield (True,i)
    for i in range(100000,100064):
        file=root(t,i)/'meta.json'
        if file.is_file() and not read(file)['success']:yield (False,i)
def run(t,lane,n):
    from sim_cpu79 import prepare_physics
    prepare_physics()
    init()
    engine=Forecast()
    for stable,i in list(cases(t))[lane::n]:
        path=A/('action-check'+TAG)/str(t)/(str(i)+'.json')
        if path.is_file():continue
        folder=root(t,i)
        meta=read(folder/'meta.json')
        if stable:tape=dict(np.load(folder/'base.npz'))
        else:
            with np.load(folder/'reference.npz')as z:tape=dict(act=z['act'],w=z['world'])
        with open(os.devnull,'w')as null, contextlib.redirect_stdout(null):
            record=probe(engine,t,meta,tape,i)
        assert record['success']==stable,(i,t)
        write(path,record)
        print(t,i,record['success'],len(record['checks']),flush=True)

def summary():
    complete=[]
    for t in range(1,5):
        for good in (True,False):
            folder=A/('action-check'+TAG)/str(t)
            paths=[folder/(str(i)+'.json')for label,i in cases(t)if label==good]
            rows=[read(p)for p in paths if p.is_file()]
            if not rows:continue
            steps=[j for r in rows for j in r['checks']]
            counts=[sum(bool(j['goals'])for j in r['checks'])for r in rows]
            roles=Counter(g['role']for j in steps for g in j['goals'])
            line=dict(task=t,stable=good,target=len(paths),done=len(rows),trials=len(steps),
                errors=max(k['max_error']for k in steps),any=sum(i>0 for i in counts),
                suggestions=sum(counts),roles=dict(roles))
            print(t,good,len(rows),len(paths),len(steps),line['any'],line['errors'],dict(roles))
            complete.append(line)
    if sum(r['done']for r in complete)==315:write(A/('audit-policy182'+TAG+'.json'),complete)
def detail():
    # Every tape must have the same native outcome and forecasted length.
    root={'before':'action-check','after':'action-check-sites'}
    totals=[]
    for t in range(1,5):
        paths=sorted((A/root['before']/str(t)).glob("*.json"))
        assert len(paths)==[0,91,62,69,93][t]
        r={}
        for path in paths:
            f='action-check-settle' if t==2 else root['after']
            first=read(path);last=read(A/f/str(t)/path.name)
            assert first['case']==last['case'] and first['success']==last['success']
            checks=first['checks'];checks2=last['checks']
            assert [e['start'] for e in checks]==[e['start']for e in checks2]
            assert max(x["max_error"] for x in checks+checks2)<1e-5
            k='success' if first['success'] else 'failure'
            initial=sorted(set(g['role']for e in checks for g in e['goals']))
            now=sorted(set(g['role']for e in checks2 for g in e['goals']))
            r.setdefault(k,[]).append(dict(case=first['case'],before=initial,after=now,
                segments=len(checks),max_error=max(x['max_error']for x in checks+checks2)))
        for k,cases0 in r.items():
            stats=dict(task=tasks[t],status=k,episodes=len(cases0),segments=sum(i['segments']for i in cases0),
              flagged_before=sum(bool(i['before'])for i in cases0),flagged_after=sum(bool(i['after'])for i in cases0),
              gained=sum(bool(i['after'])and not i['before']for i in cases0),
              removed=sum(bool(i['before'])and not i['after']for i in cases0),
              after_roles=Counter(role for i in cases0 for role in i['after']))
            print(t,k,*[stats[q]for q in ['episodes','segments','flagged_before','flagged_after','gained','removed']])
            totals.append(dict(stats,cases=cases0))
    write(A/'audit-trials182.json',totals)
if __name__=='__main__':
    os.nice(14);resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    if sys.argv[1]=='stats':summary()
    elif sys.argv[1]=='report':detail()
    else:
        try:run(*map(int,sys.argv[1:4]));os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
