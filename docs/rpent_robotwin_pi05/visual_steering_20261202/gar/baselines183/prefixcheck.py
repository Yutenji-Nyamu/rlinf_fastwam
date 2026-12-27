"""RT2 diagnosis. Can a fixed controller still finish after a policy prefix?

No network or future observations are used to choose the tested prefix.
Only the full model rollout may be counted as a policy outcome.
"""
from pathlib import Path
import json,os,sys,traceback
from world182 import init
from rtcase import bank
from physical import Episode,save
from calibration import locate
from check_landmarks import diagnostic

def rows(folder):
    return [json.loads(x)for x in (folder/'events.jsonl').read_text().splitlines()]

def run(data,source,out,seed,pairs):
    init()
    b=bank()
    demo=rows(data/'map1pear'/('full-'+str(seed)))
    live=rows(source)
    assert len(demo)==11 and all('commands' in x for x in live)
    summary=[]
    for n,skipped in pairs:
        assert 0<n<=len(live) and 0<=skipped<len(demo)
        branch=out/(str(n)+'-'+str(skipped))
        ep=Episode(b,seed,data,branch,False,False)
        try:
            loc=locate(ep.frame()[0],data/'workcell.npz')
            for t in live[:n]:
                assert t['start']==len(ep.actions)
                for c in t['commands']:ep.command('pear',c,.86)
                assert t['step']==len(ep.actions)
            first=ep.trace[0];end=ep.trace[-1]
            # Ground truth only for retrospective error measurements
            disp=((end[40:43]-first[40:43])*1000).round(2).tolist()
            pull=round((first[44]-end[44])*1000,2)
            diagnostic(ep,loc,'pear',[x['item']for x in demo[skipped:]])
            ok=ep.finish(model='none',diagnostic='pear-prefix',turns=n,skip=skipped)
            summary.append(dict(turns=n,skip=skipped,object_offset_mm=disp,drawer_mm=pull,
                     success_and_stable=ok,steps=len(ep.actions)))
            print('PREFIX',summary[-1],flush=True)
        finally:ep.close()
    save(out/'test.json',summary)
if __name__=='__main__':
    try:
        run(*map(Path,sys.argv[1:4]),int(sys.argv[4]),[tuple(map(int,s.split('-')))for s in sys.argv[5:]])
        sys.stdout.flush();os._exit(0)
    except Exception:traceback.print_exc();sys.stderr.flush();os._exit(1)
