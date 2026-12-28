"""CPU-only follow-up. Attach feedback to actual recorded rollouts, not to online labels."""
import sys,os,json,time,subprocess
from pathlib import Path
M=Path(__file__).resolve().parent
H=M.parent/'handoff182'
D=H/'recovery185'
P=H/'pi185'
C=Path('/data2')/Path.home().name/'gar183'
def read(p):return json.loads(p.read_bytes())
def reviews():
    scores=read(C/'blind185a/answers/index.json')
    sets={}
    for key,scene in scores['mapping'].items():
        for model in ['pear','fast']:
            path=C/'blind185-geometry'/model/(key+'.json')
            trial=read(path) if path.is_file() else dict(verdict='pending',sec=0)
            seq=sets.setdefault(model,[])
            s=scores['scores'][str(scene['seed'])]
            seq.append(dict(**scene,old_success=s.get('success'),decision=trial['verdict'],
                corrections=trial.get('guides',[]),seconds=round(trial['sec'],2),input=key))
    (P/'second-review.json').write_text(json.dumps(sets,indent=2))
    from collections import Counter
    for model,seq in sets.items():print(model,Counter((r['decision'],r['old_success']) for r in seq),flush=True)
if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    if 'summary' in sys.argv:
        assert (C/'blind185-geometry/summary.json').is_file()
        reviews()
        sys.exit()
    begin=time.monotonic()
    analyzed=False
    while time.monotonic()-begin<7200:
        if not analyzed and (C/'blind185-geometry/summary.json').is_file():
            try:reviews()
            except Exception as exc:print('review',repr(exc),flush=True)
            analyzed=True
        if (D/'done.json').is_file():
            subprocess.run([sys.executable,'-Bu',M/'recovery185/candidate.py'],check=True)
            break
        if (M/'five182/foreground.json').exists() and read(M/'five182/foreground.json')['name']=='error':sys.exit(2)
        time.sleep(15)
