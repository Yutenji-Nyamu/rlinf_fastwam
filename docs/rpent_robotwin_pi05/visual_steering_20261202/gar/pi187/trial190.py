"""Paired test on frozen pi187 50k. Unprivileged observations only. Keep submitted candidates per physical block."""
import os,sys,json,time,types,traceback,subprocess
from pathlib import Path
W=Path(__file__).resolve().parent
R=W.parent/'work187'
sys.path.insert(0,str(R))
import numpy as np
from challenge188 import replaces,cohort
from short190 import reserve as budget
def short(state,edits,refine=False):
    from flex187 import grouped
    if refine:
        from short190 import repaired as grouped
    origin=np.r_[state[14:20],state[6],state[20:26],state[13]].astype(float)
    act=np.tile(origin,(160,1))
    if not edits or not all(1<=e['slot']<=60 for e in edits):return None
    points,bad,adj=grouped('pi',act,edits,True)
    if not points or bad:return None
    n=max(g['slot']for g in points)
    for start in sorted(set(g['offset']for g in points)):
        last=0
        for g in sorted([g for g in points if g['offset']==start],key=lambda v:v['slot']):
            end=g['slot'];v=np.asarray(g['values'])
            cols=slice(start,start+len(v))
            lo=origin[cols] if last==0 else act[last-1,cols]
            u=(np.arange(1,end-last+1)/(end-last))[:,None]
            act[last:end,cols]=lo+(v-lo)*(u*u*(3-2*u))
            act[end:,cols]=v
            last=end
    if not np.isfinite(act).all():return None
    return act,n,points,adj
def compact(a):
    from pack187 import pose
    row=[]
    for i,q in enumerate(a.reshape(160,2,7).transpose(1,0,2)):
        events=np.flatnonzero((q[:-1,6]>.5)!=(q[1:,6]>.5))+1
        row.append(' '.join(('合'if q[j,6]<.5 else '开')+str(j+1)+'@'+','.join(map(str,np.rint(np.asarray(pose(i,q[j])[0])*1000).astype(int)))for j in events[:3]) or '保持')
    return '左'+row[0]+' 右'+row[1]
def describe(book,history,version,a,variant):
    snapshot='当前稿编号 '+str(version-1)+'。位置为指垫中心毫米。'
    if version>1:
        snapshot+=' 之前各稿如下。'
        for k,(d,ch,m) in enumerate(book[:-1]):
            snapshot+=f' 稿{k} '+compact(d)
        prev=history[-1]
        from receipt188 import changes,report
        points=changes(book[-2][0],a,prev['answer']['edits'],prev['commit']['goals'])
        if variant!='noerror':snapshot+=' '+report(points)
        snapshot+=' 比较整个接触动作，不能只凭这些距离选择。'
    elif history:
        snapshot+=' 上段实际执行'+str(history[-1]['executed'])+'步。'+history[-1]['answer']['note'][:78]+'。根据新图重新确认是否如愿。'
    return snapshot
def driver():
    v=types.ModuleType('review10driver')
    loc=R.parents[1]/'handoff182/astra187'
    sys.path.insert(1,str(loc))
    v.__file__=str(loc/'review10driver.py')
    src=Path(v.__file__).read_text()
    src=replaces(src,'if v3:from reviewlimit187 import budget,feedback','if v3:from short190 import reserve as budget; from reviewlimit187 import feedback')
    src=replaces(src,'            rounds=(1+budget(', '            auto=v3 and len(history)==10\n            rounds=0 if auto else (1+budget(')
    src=replaces(src,'            seen=[]','            seen=[]; book=[]; take=160')
    src=replaces(src,"                    data['panel_revision']=revision","""                    data['panel_revision']=revision
                    tag=out.parent.name
                    data['kind']='learn188';data['experiment']=tag
                    book.append((act.copy(),channel,list(changes)))
                    data['plan']+='\\n'+describe(book,history,version,act,tag.split('-')[-1])
                    if tag.startswith('ten-'):
                        from short190 import notice as message
                        warning=message(ep.limit-ep.step,10-len(history)-1)
                        if warning:data['plan']+='\\n'+warning
                    if tag.endswith('-adjust'):
                        from focus189 import added
                        data['plan']+='\\n'+added(act,t)
                    data['context']=data['context'].replace('Accept v'+str(version)+' or edit only the necessary slots.','Review this plan.')""")
    src=replaces(src,'                adjusted=[]',"""                adjusted=[]
                take=160
                def valid_length(n):
                    return 1<=n<=160
                raw=ans.copy()
                rec['asked']=raw
                if tag.startswith('ten-'):rec['review_profile']='task-reobserve-v2-tail'
                if ans['decision']=='pick':
                    k=ans['draft']
                    if 0<=k<len(book):act,channel,changes=book[k];rec['chosen']=k
                    else:rec['invalid']='missing draft'
                    ans=dict(ans,decision='accept',style='keep',edits=[])
                if ans['decision']=='direct':
                    direct=short(rt.trace(ep)[0],ans['edits'],True)
                    if direct is not None and valid_length(direct[1]):
                        act,take,changes,adjusted=direct
                        rec['direct']=take
                        ans=dict(ans,decision='accept',style='keep',edits=[])
                    else:
                        rec['invalid']='direct infeasible or malformed'
                        ans=dict(ans,decision='edit' if ans['edits'] else 'accept',style='keep')
                if ans['decision']=='accept':ans=dict(ans,edits=[],style='keep')
                if ans.get('until') and not rec.get('direct'):
                    if valid_length(ans['until']):take=ans['until']
                    else:rec['invalid']='outside plan horizon'
                rec['answer']=ans""")
    src=replaces(src,'            with patch.object(task,',"""            before=ep.step
            with patch.object(task,""")
    src=replaces(src,'                for a in act:', '                for a in act[:take]:')
    src=replaces(src,'            if recorder is not None:',"""            assert 0 < ep.step-before <= take
            if auto:
                np.save(out/f'auto-{before:03d}.npy',act)
                history[-1].setdefault('autonomous_tail',[]).append(dict(start=before,executed=ep.step-before,noise=noise))
            else:
                rec['executed']=ep.step-before
            put(out/'trace.json',history)
            if recorder is not None:""")
    v.describe=describe
    v.short=short
    exec(compile(src,'revisions-driver','exec'),vars(v))
    sys.modules[v.__name__]=v
def check(rows,rev):
    from receipt187 import used
    for r in rows:
        assert r['revision']==rev and 1<=r['calls']==len(r['history'])<=10 and r['settle']==0
        assert sum(h.get('executed',0)+sum(t['executed'] for t in h.get('autonomous_tail',[]))for h in r['history'])==r['steps']
        for j,h in enumerate(r['history']):
            assert h['budget']==budget(h['start'],[700,800,700,800,500][r['t']],j,h['version'])
    return dict(protocol='candidate3x10',wins=sum(r['success']for r in rows),usage=used(rows))
def run():
    import suite187 as a
    driver()
    a.SPOOL=a.V/'learn188'
    a.__file__=str(Path(__file__).resolve())
    a.verify=check
    if sys.argv[1]=='client':
        a.resident(Path(sys.argv[2]),int(sys.argv[3]))
        sys.stdout.flush();sys.stderr.flush();os._exit(0)
    keyset=cohort(a)
    assert len(keyset)==32
    tag=sys.argv[1]
    if tag=='check':
        from receipt188 import changes
        from flex187 import grouped
        path=a.U/'contact188-6-18/1-74-pi'
        z=np.load(path/'executed.npz')
        x=np.load(path/'frame-000.npy')
        print('driver OK',compact(x),len(keyset),a.launch.online(a.SPOOL,('pi',)))
        from focus189 import added
        assert all(added(x,t) for t in range(5))
        assert short(z['states'][0],[dict(arm='left',slot=22,target='opening',values=[.6])])[1]==22
        return
    assert tag in ['matrix','adjust','revise','noerror','controls']
    if tag!='matrix':
        subset=a.w.read(W/'early'/(tag+'-cases.json'))
        assert set(subset)<=set(a.manifest()) and len(subset)==len(set(subset))
        keyset=subset
    root=a.H/'pi187/mid50'
    ck=root/'pinned/global_step_50000'
    rev=a.w.revision(ck)
    assert rev==a.w.read(root/'pinned.json')['sha256']
    out=a.U/('learn188-'+tag);out.mkdir(exist_ok=True)
    a.w.save(out/'model187.json',dict(ck=50000,sha256=rev,protocol='candidate3x10',variant=tag))
    a.w.save(out/'keys.json',keyset)
    a.manifest=lambda:keyset
    from midwatch187 import F,read
    assert read(F/'foreground.json')['name']=='pi187_astra_'+tag
    if (out/'done.json').exists():return
    a.need_reviewer(out)
    res=a.review(ck,rev,out)
    a.w.save(out/'done.json',res)
    print(res,flush=True)
if __name__=='__main__':run()
