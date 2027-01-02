"""Project-only worker. This CLI home is private to the Linux GAR launcher, never a global login."""
import os,sys,json,hashlib,fcntl,time,re,stat,tempfile,threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import edge189 as engine
from edge189 import ROOT,HOME,BIN,keypattern
BASE=Path(__file__).resolve().parent
V=Path((BASE/'project.path').read_text())
DIRS=('round10pi','pure188','learn188')
jobs={(z['t'],z['s']):z for z in json.loads((BASE/'bank.json').read_bytes())}
logfile=ROOT/'usage190.jsonl'
lock=threading.Lock()
def allow(b):
    if not b:raise ValueError('outside GAR scope')
def own(p,mode,dir=False):
    s=p.lstat()
    allow((stat.S_ISDIR(s.st_mode) if dir else stat.S_ISREG(s.st_mode)) and s.st_uid==os.getuid() and not s.st_mode&mode)
def ready():
    for p in [ROOT,BASE,HOME]:own(p,0o077,True)
    own(HOME/'auth.json',0o077)
    own(BIN,0o022)
    for p in (V,*(V/k for k in DIRS)):own(p,0o022,True)
    allow(V.resolve()==V and V.parts[-3:]==('handoff182','astra187','v2'))
    allow(len(jobs)==240 and engine.forms.MODEL=='gpt-6.3-astra')
    allow(engine.yes())
def audit(kind,group,key,**values):
    row=dict(time=round(time.time(),2),event=kind,queue=group,request=key,**values)
    with lock,logfile.open('a')as f:f.write(json.dumps(row,separators=(',',':'))+'\n')
def validate(k,t,s,b):
    allow(k in DIRS and (t,s) in jobs)
    if k=='pure188':
        allow(set(b)=={'kind','scene','obs','trace'} and b['kind']=='native188' and b['scene']==jobs[t,s])
        allow(b['obs']['kind']=='observation' and len(b['obs']['images'])==3 and isinstance(b['trace'],list))
        return
    keys={'images','context','plan','prior','issue','version','protocol','panel_revision','budget'}
    modern=b.get('kind')=='learn188'
    if modern:
        keys.update(('kind','experiment'))
        allow(b['experiment'].startswith('ten-' if k=='round10pi' else 'learn188-'))
    limit=12 if b['protocol']=='budget12' else 10
    if limit==12:
        allow(modern and ((k=='learn188' and re.fullmatch(r'learn188-dev192-[a-z0-9]+',b['experiment'])) or
                          (k=='round10pi' and b['experiment'].startswith('ten-'))))
    allow(set(b)==keys and (k=='round10pi' or modern) and b['protocol']=='budget'+str(limit))
    allow(len(b['images'])==4 and b['context'].startswith('Review one unexecuted dual-arm GAR draft.'))
    allow(re.fullmatch('[0-9a-f]{64}',b['panel_revision']))
    x=b['budget']
    allow(x['episode_max']==limit and x['block_max']==3 and 1<=x['episode_call']<=limit and 1<=x['block_call']<=3)
def read(f):
    k=f.parent.name
    allow(k in DIRS and f.parent==V/k and f.resolve()==f)
    own(f.parent,0o022,True);own(f,0o002)
    match=keypattern.fullmatch(f.name)
    allow(match and 0<f.stat().st_size<12_000_000)
    raw=f.read_bytes();h=hashlib.sha256(raw).hexdigest()
    allow(h==match[3])
    b=json.loads(raw);t,s=map(int,match.groups()[:2])
    validate(k,t,s,b)
    return b,t,h
def active(d):
    return (d/'ready').is_file() and not (d/'done').exists() and not (ROOT/'pause190').exists()
def answer(f):
    k=f.parent.name
    dest=f.with_suffix('.answer')
    if dest.exists() or not active(f.parent):return
    try:b,t,h=read(f)
    except Exception:
        audit('blocked',k,hashlib.sha256(f.name.encode()).hexdigest())
        return
    cached=ROOT/'receipts190'/h
    # Claim once, including after process restarts. Never bill again for an ambiguous result.
    claim=ROOT/'claims190'/h
    if cached.exists():data=cached.read_bytes()
    else:
        try:claim.touch(exist_ok=False)
        except FileExistsError:
            # One manual recovery ticket per digest, only after checking both ledgers.
            ticket=ROOT/'retry190'/h
            if not ticket.is_file() or dest.exists() or cached.exists() or not active(f.parent):return
            own(ticket,0o077)
            if ticket.read_text().strip()!=h:return
            try:ticket.rename(ticket.with_suffix('.used'))
            except FileNotFoundError:return
            audit('manual_retry',k,h,task=t)
        if dest.exists() or not active(f.parent):claim.unlink();return
        if not (ROOT/'retry190'/(h+'.used')).exists():audit('request',k,h,task=t)
        try:
            with tempfile.TemporaryDirectory(dir=ROOT) as d:result=engine.execute(b,t,Path(d))
            usage=result.get('usage') or result.get('stats',{}).get('usage') or {}
            audit('receipt',k,h,task=t,**{x:int(usage.get(x,0)) for x in ['input_tokens','cached_input_tokens','output_tokens']})
            data=json.dumps(dict(result,input_sha=h),allow_nan=False,separators=(',',':')).encode()
            tmp=cached.with_suffix('.writing');tmp.write_bytes(data);tmp.replace(cached)
        except Exception as exc:
            audit('needs_review',k,h,error=type(exc).__name__)
            raise
    tmp=dest.with_suffix('.answer190')
    with tmp.open('xb') as stream:stream.write(data)
    try:os.link(tmp,dest)
    except FileExistsError:pass
    finally:tmp.unlink(missing_ok=True)
def test():
    import collections
    good=collections.Counter();expected=collections.Counter();pack={}
    for k in DIRS:
        for f in (V/k).glob('*.query'):
            if not f.with_suffix('.answer').is_file():continue
            if k=='pure188' and json.loads(f.read_bytes()).get('kind')=='contact188':continue
            expected[k]+=1
            try:b,t,h=read(f)
            except Exception:continue
            pack[k]=(b,t,int(keypattern.fullmatch(f.name)[2]));good[k]+=1
    print('accepted',dict(good),'expected',dict(expected),flush=True)
    allow(len(good)==3 and good==expected)
    b,t,s=pack['learn188'];z=dict(b,experiment='ten-mid-gar187-five-100000')
    validate('round10pi',t,s,z)
    v12=dict(b,experiment='learn188-dev192-brief',protocol='budget12',budget=dict(b['budget'],episode_max=12,episode_call=12))
    validate('learn188',t,s,v12)
    for bad in (dict(v12,budget=dict(v12['budget'],episode_call=13)),dict(v12,experiment='learn188-any')):
        try:validate('learn188',t,s,bad)
        except ValueError:continue
        raise RuntimeError('experiment scope')
    for k,i,j,r in [('outside',t,s,b),('pure188',t,s,b),('learn188',t,-1,b),('learn188',t,s,dict(b,model='other')),('learn188',t,s,dict(b,context='free chat')),('learn188',t,s,dict(b,budget=dict(b['budget'],episode_max=80)))]:
        try:validate(k,i,j,r)
        except ValueError:continue
        raise RuntimeError('rejection check')
    engine.V=V
    engine.check(False)
    print('six denials OK. No model usage.')
def report():
    from collections import Counter
    events=Counter();usage=Counter();sent=set();done=set()
    if logfile.exists():
        for text in logfile.read_text().splitlines():
            a=json.loads(text);i=a['event'];events[i]+=1
            if i=='request':sent.add(a['request'])
            if i=='receipt':
                done.add(a['request'])
                for k in ['input_tokens','cached_input_tokens','output_tokens']:usage[k]+=a[k]
    print('project GAR only',DIRS,'events',dict(events),'duplicate',events['request']-len(sent),'unresolved',len(sent-done),'tokens',dict(usage))
# One outstanding review per simulated scene. Same capacity for direct and GAR.
SCENES = 16


def pending(d, live, ignored):
    # Directory order is unrelated to submission time. A busy scene can starve.
    names = set(os.listdir(d))
    waiting = []
    for name in names:
        if not name.endswith('.query') or name[:-6]+'.answer' in names:
            continue
        f = d/name
        if f in live or f in ignored or not keypattern.fullmatch(name):
            continue
        try:
            waiting.append((f.lstat().st_mtime_ns, f))
        except FileNotFoundError:
            continue
    return [f for _, f in sorted(waiting)]


def serve():
    stop=ROOT/'pause190'
    for k in ('receipts190','claims190'):(ROOT/k).mkdir(exist_ok=True,mode=0o700)
    with (ROOT/'guard190.lock').open('a') as lf, ThreadPoolExecutor(SCENES)as pool:
        fcntl.flock(lf,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (ROOT/'guard190.pid').write_text(str(os.getpid()))
        live={};ignored=set();tick=0
        scanned={}
        while not stop.exists():
            if time.monotonic()>=tick:
                ready();tick=time.monotonic()+300
                (ROOT/'healthy190').touch()
            for f,x in list(live.items()):
                if x.done():
                    del live[f]
                    if x.exception():
                        # Isolate the failed scene. Unrelated tasks continue to get receipts.
                        print('pending review',f.parent.name,f.name.split('.')[1][:10],type(x.exception()).__name__,flush=True)
                    if not f.with_suffix('.answer').exists():ignored.add(f)
            for k in DIRS:
                d=V/k
                if not active(d):continue
                pulse=d/'pc-pi'
                if pulse.exists() and pulse.read_bytes()!=b'gar190' and time.time()-pulse.stat().st_mtime<180:continue
                if not pulse.exists() or time.time()-pulse.stat().st_mtime>15:
                    p=d/'ping190.tmp';p.write_bytes(b'gar190');p.replace(pulse)
                if len(live)>=SCENES:continue
                # New requests arrive by atomic rename. Skip unchanged directories.
                stamp=d.stat().st_mtime_ns
                if scanned.get(d)==stamp:continue
                for f in pending(d, live, ignored):
                    if len(live)>=SCENES:break
                    live[f]=pool.submit(answer,f)
                else:
                    scanned[d]=stamp
            time.sleep(.05)
if __name__=='__main__':
    ready()
    {'test':test,'status':report,'serve':serve}[sys.argv[1]]()
