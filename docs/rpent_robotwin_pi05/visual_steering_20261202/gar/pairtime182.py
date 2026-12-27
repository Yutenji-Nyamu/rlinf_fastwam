"""Same cold start for the separate and paired midpoint schedules. Isolated from scores."""
import os,sys,time,signal,subprocess
from unittest.mock import patch
from lanecheck182 import ROOT,ev,mid,read,save,A,same,T,open_slot,PANEL
D=ROOT/'separate'
def compare():
    assert open_slot()
    path=mid.CK
    rev=ev.revision(path)
    launch=ev.launch
    def derive(client,cmd,cfg,log):
        if client:
            assert cmd[2]==A/'rollout182.py'
            cmd=[*cmd[:2],A/'halfroll182.py',*cmd[3:]]
        return launch(client,cmd,cfg,log)
    first=D/'scores';second=D/'autonomous'
    second.mkdir()
    times=[]
    with patch.object(ev,'Q',D/'live.json'),patch.object(ev,'launch',derive),mid.match(T,mid.OFFICIAL/ev.TASKS[T]/'bank.json'),ev.servers(first,path,rev,12)as service:
        for dst in [first,second]:
            times.append(ev.group(dst,T,[5],service,24,rev,48)['wall'])
    ev.idle()
    passed=0
    for s in PANEL[T]['seeds']:
        for dst,base in ((first,mid.REACT),(second,mid.AUT)):
            tail=dst.relative_to(D)/str(T)/'5'/str(s)
            a=read(D/tail/'result.json')
            if dst==second:assert not (D/tail/'reaction.jsonl').stat().st_size
            passed+=int(same(a,read(ROOT/'pair'/tail/'result.json'))and same(a,read(base/str(T)/'5'/str(s)/'result.json')))
    def details(root):
        model=read(root/'scores/model.json')
        profiles=[read(p) for p in root.rglob('profile.json')]
        return dict(load=round(model['seconds'],2),peak_mib=max(max(r['peak_mib'])for r in profiles),
            min_host=min(r['min_host']for r in profiles),failures=sum(r['affected'] for r in profiles[:1 if root!=D else 2]))
    rec=dict(matches=passed,separate=round(sum(times),2),together=read(ROOT/'paired-check.json')['together'],
             separate_profile=details(D),together_profile=details(ROOT/'pair'))
    save(D/'proof.json',rec)
    print(rec,flush=True)
    assert passed==96
def watch():
    while open_slot() and not (ROOT/'exit.json').exists():time.sleep(2)
    if not open_slot()or read(ROOT/'exit.json')['rc']or read(ROOT/'paired-check.json')['matches']!=96:return
    ev.idle()
    if not open_slot() or ev.base.resources()['free_data_GiB']<45:return
    D.mkdir()
    p=subprocess.Popen([sys.executable,'-Bu',__file__,'compare'],cwd=A,start_new_session=True)
    try:
        while p.poll() is None and open_slot():time.sleep(2)
    finally:
        if p.poll()is None:
            for sig in (signal.SIGTERM,signal.SIGKILL):
                try:os.killpg(p.pid,sig)
                except ProcessLookupError:break
                time.sleep(2)
        save(D/'exit.json',dict(rc=p.wait(),at=time.time()))
if __name__=='__main__':
    {'compare':compare,'watch':watch}[sys.argv[1]]()
