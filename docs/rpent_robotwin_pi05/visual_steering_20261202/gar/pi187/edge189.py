"""Linux runner for official CLI on a single trusted account. Only the card owner's existing observation spools."""
from pathlib import Path
import sys,os,subprocess,shutil,time,re,json,hashlib,tempfile,base64,io,threading,types,copy,fcntl
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from rpent_feedback import planner_history
from rpent187 import TASKS,briefing
W=Path(__file__).resolve().parent
sys.path.insert(0,str(W.parent/'work187'))
V=W.parents[1]/'handoff182/astra187/v2'
ROOT=Path.home()/'.local/share/gar187'
BIN=ROOT/'cli/0.180.0-linux-x64/codex'
HOME=ROOT/'astra'
os.umask(0o077)
os.environ.update(CODEX_HOME=str(HOME),NO_PROXY='127.0.0.1,localhost',CUDA_VISIBLE_DEVICES='')
if 'GAR_REVIEW_HTTPS' in os.environ:
    os.environ.update(HTTPS_PROXY=os.environ['GAR_REVIEW_HTTPS'],HTTP_PROXY=os.environ['GAR_REVIEW_HTTPS'])
import formats189 as forms
def yes():
    return (HOME.is_dir() and not HOME.is_symlink() and HOME.stat().st_uid==os.getuid() and HOME.stat().st_mode&0o777==0o700
            and subprocess.run([BIN,'login','status'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=10).returncode==0)
def execute(body,t,folder,probe=False):
    assert body.get('kind')=='native188' or body.get('protocol') in ('budget10','budget12')
    if body.get('kind')=='native188':
        c=body['scene']
        ns=dict(vars(forms),PCROOT=folder,TASK=c['text'],BIN=BIN,planner_history=planner_history)
        src=forms.PLANNER.replace('Maximum native actions 700.',f"Maximum native actions {c['limit']}.")
        # The Linux CLI can emit item.completed/error before turn.started.
        # Require successful completion and exactly one agent message, as for GAR.
        src=src.replace('e["item"]["type"]!="reasoning"', 'e["item"]["type"]=="agent_message"')
        src=src.replace("    replies=[]", "    completed=False\n    replies=[]")
        src=src.replace('if e.get("type")=="turn.completed":usage=', 'if e.get("type")=="turn.completed":completed=True;usage=')
        src=src.replace("if proc.returncode or len(replies)!=1", "if proc.returncode or not completed or len(replies)!=1")
        assert 'not completed or len(replies)' in src and 'e["item"]["type"]=="agent_message"' in src
        if t:src=src.replace('Keep the drawer open during placement. ','')
        exec(compile(src,'direct planner','exec'),ns)
        obj,stats=ns['planner'](body['obs'],body['trace'],True)
        return dict(answer=obj,stats=stats)
    assert body.get('kind')!='contact188'
    import reviewlimit187
    ns=dict(vars(forms),BIN=BIN,schema=copy.deepcopy(forms.schema_review),briefing=briefing,RULES=forms.RULES)
    if body.get('kind')=='learn188':
        import lesson189
        decision=lesson189.rules
        sh=ns['schema']
        sh['properties']['decision']['enum']+=['pick','direct']
        for name,hi in [('draft',body['budget']['block_call']-1),('until',160)]:
            sh['properties'][name]=dict(type='integer',minimum=0,maximum=max(1,hi))
            sh['required'].append(name)
        body['plan']+='\n本题要点。'+lesson189.tasknotes(t)
    else:
        decision=reviewlimit187.decision
    ns.update(decision=decision,TASKS=TASKS)
    request=forms.ASK
    if body.get('protocol')=='budget12':
        assert body.get('kind')=='learn188' and body['budget']['episode_max']==12
        assert request.count("v3=x.get('protocol')=='budget10'")==1
        assert request.count("a['protocol']='budget10' if v3")==1
        request=request.replace("v3=x.get('protocol')=='budget10'","v3=x.get('protocol')=='budget12'")
        request=request.replace("a['protocol']='budget10' if v3","a['protocol']='budget12' if v3")
    exec(compile(request,'GAR review','exec'),ns)
    return ns['ask'](body,folder,t)
def packet(f):
    key=keypattern.fullmatch(f.name)
    assert key and not f.is_symlink() and f.stat().st_uid==os.getuid() and f.stat().st_mode&0o002==0 and f.stat().st_gid==os.getgid()
    b=f.read_bytes()
    assert hashlib.sha256(b).hexdigest()==key[3]
    return json.loads(b),int(key[1]),key[3]
keypattern=re.compile(r'([0-4])-(\d+)-pi\.([0-9a-f]{64})\.query')
def entry(f):
    out=f.with_suffix('.answer')
    if out.exists():return
    r,t,h=packet(f)
    with tempfile.TemporaryDirectory(dir=ROOT)as d:
        result=execute(r,t,Path(d))
        result['input_sha']=h
        tmp=out.with_suffix('.edge')
        tmp.write_text(json.dumps(result,allow_nan=False,separators=(',',':')))
        try:os.link(tmp,out)
        except FileExistsError:pass
        finally:tmp.unlink(missing_ok=True)
def check(signed):
    import unittest.mock as m
    seen=[]
    for k in ['round10pi','pure188','learn188']:
        f=next((p for p in (V/k).glob('*.query')if p.with_suffix('.answer').exists() and not p.is_symlink() and (k!='pure188' or json.loads(p.read_bytes())['kind']=='native188')),None)
        if not f:continue
        x,t,h=packet(f)
        if k=='round10pi' and x.get('protocol')!='budget10':continue
        with tempfile.TemporaryDirectory(dir=ROOT)as folder:
            if signed:
                assert yes()
                a=execute(x,t,Path(folder))
                assert a.get('model')=='gpt-6.3-astra' or 'stats'in a
                print('real',k,a.get('decision','direct'),flush=True)
                return
            def verify(call,**kw):
                assert call[0]==str(BIN) and '--no-subagents'in call and '--ephemeral'in call and '--ignore-user-config'in call
                assert kw['input'] and call.count('--image')==(3 if k=='pure188'else 4)
                seen.append(k)
                raise StopIteration
            try:
                with m.patch.object(subprocess,'run',verify):execute(x,t,Path(folder))
            except StopIteration:pass
    assert len(seen)>=2
    print('format-only',seen,flush=True)
def serve():
    # Existing desktop heartbeat has priority. Only advertise after validating a real model call.
    verified=False;expire=time.time()+4*3600
    with ThreadPoolExecutor(8)as pool:
        live={};bad=0
        while not(W/'edge.off').exists():
            if not verified:
                if not yes():
                    if time.time()>expire:return
                    time.sleep(30);continue
                try:check(True)
                except Exception as e:
                    print('login succeeded, model probe failed',type(e).__name__,flush=True)
                    return
                verified=True
            for f,future in list(live.items()):
                if future.done():
                    del live[f]
                    if future.exception():
                        print('request failed',type(future.exception()).__name__,flush=True)
                        bad+=1
                    else:bad=0
            if bad>=3:return
            for k in ['pure188','learn188','round10pi']:
                d=V/k
                if not (d/'ready').is_file() or (d/'done').exists():continue
                pulse=d/'pc-pi'
                if pulse.exists() and pulse.read_bytes()!=b'edge189' and time.time()-pulse.stat().st_mtime<165:continue
                if not pulse.exists() or time.time()-pulse.stat().st_mtime>15:
                    tmp=d/'edge189.tmp'
                    tmp.write_bytes(b'edge189');tmp.replace(pulse)
                if len(live)>=8:continue
                for f in sorted(d.glob('*.query'),key=lambda z:z.stat().st_mtime):
                    if f in live or not keypattern.fullmatch(f.name)or f.with_suffix('.answer').exists():continue
                    if k=='pure188'and json.loads(f.read_bytes()).get('kind')!='native188':continue
                    live[f]=pool.submit(entry,f)
                    if len(live)>=8:break
            time.sleep(2)
if __name__=='__main__':
    with (W/'edge.lock').open('a+')as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if sys.argv[1]=='check':check(False)
        elif sys.argv[1]=='serve':serve()
        else:raise ValueError
