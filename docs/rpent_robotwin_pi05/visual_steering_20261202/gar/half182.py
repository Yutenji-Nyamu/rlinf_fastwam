"""One joint checkpoint, five stratified 48-scene panels. This process never schedules training."""
import os, shutil, subprocess, sys, time, traceback
from pathlib import Path
from unittest.mock import patch
from build182 import A,W,M,JOBS,read,write
import eval182 as ev
from guard182 import confirmed
from budget182 import length

N=100000
HOME=W/'mid182'
JOB=JOBS/'gar182-five'
CK=JOB/'checkpoints'/f'global_step_{N}'
NATIVE=M/'native-mid182'
PANEL=read(A/'halfseeds182.json')
BASE=ev.base
OFFICIAL=ev.D/'tasks'
AUT=HOME/'autonomous'/str(N)
REACT=HOME/'scores'/str(N)
STATUS=HOME/'progress.json'
ROWS=HOME/'panel.json'

def bank(t):
    row=PANEL[t]
    folder=OFFICIAL/ev.TASKS[t]
    b=read(folder/'bank.json')
    assert row['task']==b['task']==folder.name
    assert row['sha256']==ev.digest(b['by_seed'])==b['sha256']
    assert len(set(b['seeds']))==192 and len(set(row['seeds']))==48
    assert set(row['seeds'])<=set(b['seeds'])
    return b

def precheck():
    assert length('joint')==2*N and ev.CARDS==(5,6)
    edges=read(W/'joint/draws32.json')['edges']
    assert edges[15:17]==[N,106500]
    for t in range(5):
        b=bank(t)
        if t==0:
            rows=BASE.collect(OFFICIAL/b['task'],b)
            assert len(rows)==192 and sum(r['success'] for r in rows)==157
    return True

def eligible(q,part,saved,complete):
    return (part==15 and q.get('stage')=='gar182_prefill' and q.get('mode')=='joint'
            and q.get('part')==15 and q.get('batch')==32 and q.get('cards')==[5,6]
            and saved==complete==q.get('at')==N and q.get('to')==106500)

def check_boundary():
    p=read(M.parent/'train182-joint-32-12/active159.json')['part']
    assert eligible(read(ev.Q),p,confirmed(JOB,'joint'),read(W/'joint/completed14.json')['stop'])
    assert read(A/'foreground.json')['name']=='learn_joint' and not (A/'hold.eval').exists()

def freeze():
    rev=ev.revision(CK)
    copy=HOME/'pinned'/CK.name
    for tail in ('size_policy.json','actor/model_state_dict/full_weights.pt'):
        dst=copy/tail
        dst.parent.mkdir(parents=True,exist_ok=True)
        tmp=dst.with_suffix('.tmp')
        shutil.copyfile(CK/tail,tmp)
        tmp.replace(dst)
    assert ev.revision(copy)==rev
    write(HOME/'pinned.json',dict(sha256=rev,step=N,time=time.time()))
    return rev

def cpu():
    import follow182 as f
    d=HOME/'follow'
    d.mkdir(exist_ok=True,parents=True)
    cases=f.check('joint',False)
    write(d/'cases.json',cases)
    out=d/f'{N}.json'
    f.launch(CK,out,'joint')
    r=read(out)
    assert r['groups']==cases['groups'] and r['probes']==cases['outputs']
    write(d/'done.json',dict(groups=r['groups'],outputs=r['probes'],time=time.time()))

def put(t,mode,results):
    p= PANEL[t]
    marks=dict(zip(p['seeds'],p['marks']))
    assert len(results)==48 and {r['seed'] for r in results}==set(marks)
    rows=read(ROWS) if ROWS.exists() else {}
    by=rows.setdefault(p['task'],{})
    by[mode]={str(r['seed']):dict(success=bool(r['success']),steps=r['steps'],mark=marks[r['seed']],
                                 calls=len(r['calls'])) for r in results}
    write(ROWS,rows)
    write(STATUS,dict(time=time.time(),task=p['task'],mode=mode,n=48,success=sum(int(r['success']) for r in results)))
    print(read(STATUS),flush=True)

def match(t,path):
    # The official group() takes the first size entries. Only this driver's list is reordered.
    raw=ev.read
    def fetch(file):
        b=raw(file)
        if Path(file)==path:
            seeds=PANEL[t]['seeds']
            b=dict(b,seeds=seeds+[i for i in b['seeds'] if i not in seeds])
        return b
    return patch.object(ev,'read',fetch)

def run_gar(rev):
    original=ev.launch
    def launch(client,cmd,cfg,log):
        if client:
            assert cmd[2]==A/'rollout182.py'
            cmd=[*cmd[:2],A/'halfroll182.py',*cmd[3:]]
        return original(client,cmd,cfg,log)
    AUT.mkdir(parents=True,exist_ok=True)
    with patch.object(ev,'Q',HOME/'wave.json'),patch.object(ev,'launch',launch),ev.servers(REACT,CK,rev,12) as pool:
        for t,p in enumerate(PANEL):
            b=bank(t)
            with match(t,OFFICIAL/p['task']/'bank.json'):
                ev.group(REACT,t,[5],pool,24,rev,48,[(AUT,rev,[5])],same_model=True)
                for mode,out in [('reactive',REACT),('autonomous',AUT)]:
                    left,res=ev.receipts(out,t,[5],p['seeds'],rev,b)
                    assert not left
                    for r in res:
                        assert r['text']==b['by_seed'][str(r['seed'])]['text']
                        if mode=='autonomous':
                            assert len(r['events'])==len(r['calls'])==(r['steps']+159)//160
                            assert not (out/str(t)/'5'/str(r['seed'])/'reaction.jsonl').stat().st_size
                    put(t,mode,res)
    ev.idle()

def native(t):
    b=bank(t)
    seeds=PANEL[t]['seeds']
    if t==0:
        rows=BASE.collect(OFFICIAL/b['task'],b)
        return put(t,'native',[r for r in rows if r['seed'] in seeds])
    folder=HOME/'native'/b['task']
    folder.mkdir(parents=True,exist_ok=True)
    ev.save(folder/'bank.json',b)
    for trial in range(4):
        rows=BASE.collect(folder,b)
        todo=[s for s in seeds if s not in {r['seed'] for r in rows}]
        if not todo:return put(t,'native',rows)
        if trial==3 or (A/'hold.eval').exists():raise RuntimeError('native incomplete')
        BASE.wave(folder,'eval',todo,12 if trial==0 else 8,b)

def run_native():
    # Use 181's exact worker and service in a private directory. Keep children in this session.
    owned=[]
    spawn=subprocess.Popen
    def scoped(*a,**kw):
        kw['start_new_session']=False
        child=spawn(*a,**kw)
        if a and isinstance(a[0],list) and str(BASE.O/'cabinet_policy73.py') in a[0]:owned.append(child)
        return child
    with patch.object(BASE,'D',NATIVE),patch.object(subprocess,'Popen',scoped):
        try:
            ev.idle()
            for card in ev.CARDS:BASE.service(card)
            for card in ev.CARDS:BASE.ensure(card)
            for t in range(1,5):native(t)
        finally:
            for child in owned:ev.end(child)
    ev.idle()

def summarize():
    by=read(ROWS)
    out={}
    for p in PANEL:
        data=by[p['task']]
        assert set(data)=={'reactive','autonomous','native'}
        def report(keys):
            def gain(a,b):
                return sum(data[a][k]['success'] and not data[b][k]['success'] for k in keys)
            return dict(n=len(keys),wins={a:sum(data[a][k]['success'] for k in keys) for a in data},
                        rescued=gain('reactive','autonomous'),lost=gain('autonomous','reactive'))
        out[p['task']]={kind:report([str(s) for s,m in zip(p['seeds'],p['marks']) if kind=='all' or m==kind])
                        for kind in ('all','new')}
    write(HOME/'paired.json',out)
    return out

def main():
    check_boundary()
    precheck()
    rev=freeze()
    native(0)
    proc=subprocess.Popen([sys.executable,'-Bu',__file__,'follow'],cwd=A,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
    errors=[]
    for name,run in [('gar',lambda:run_gar(rev)),('native',run_native),('paired',summarize)]:
        try:run()
        except Exception:
            traceback.print_exc()
            errors.append(name)
    if proc.wait()!=0:errors.append('follow')
    write(HOME/'result.json',dict(step=N,errors=errors,time=time.time(),sha256=rev))
    if errors:raise RuntimeError(errors)

if __name__=='__main__':
    if sys.argv[1]=='follow':cpu()
    elif sys.argv[1]=='check':print(precheck())
    elif sys.argv[1]=='run':main()
    else:raise ValueError(sys.argv)
