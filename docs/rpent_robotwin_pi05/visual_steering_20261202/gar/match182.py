"""Compare complete decision records at the recorded horizons. Only unused baseline metrics may differ."""
import os,sys,json,collections
from pathlib import Path
from unittest.mock import patch
import numpy as np
A=Path(__file__).resolve().parent
M=A.parent;G=M.parent
sys.path.insert(0,str(M))
from verifycases176 import replay,module
from decision182 import select
import verify148
def compare(w,h):
    outcome=collections.Counter()
    changes=collections.Counter();total=0
    manifest='selected152.json' if w==50 else 'matrix175.json'
    info=json.loads((h/manifest).read_bytes())
    if isinstance(info,dict):info=info['records']
    ctor=verify148.Controller50 if w==50 else verify148.Controller
    counts=collections.Counter()
    files=0
    for item in info:
        for file in (h/'rollouts'/item['label']/'formal/A').glob('seed-*/reaction.jsonl'):
            files+=1
            for line in file.read_text().splitlines():
                r=json.loads(line);total+=1
                before=replay(r,ctor,w)
                with patch.object(verify148,'select',select):
                    after=replay(r,ctor,w)
                assert before[1:-1]==after[1:-1]
                a,b=json.loads(before[0]),json.loads(after[0])
                assert (a['outcome'],a['executed_goals'],a.get('stop'))==(r['outcome'],r['executed_goals'],r.get('stop'))
                k=a['decision']['route']
                checks=before[-1];seen=after[-1]
                counts['with_alt']+=int(len(a['attempts'])>1)
                counts['prior_inspect']+=sum(v is True for v,n in checks)
                counts['now_inspect']+=sum(v is True for v,n in seen)
                if b['attempts'] and b['attempts'][0].pop('skipped_comparison',False):
                    assert k in ('prevent','regrasp','reacquire')and b['attempts'][0]['metrics']=={}
                    assert a['attempts'][0]['why']=='compare'
                    a['attempts'][0]['metrics']={}
                    checks.pop(next(i for i,(v,n)in enumerate(checks)if v is True))
                    changes[k]+=1
                assert checks==seen and a==b,(w,file,r['start'])
                outcome[a['outcome']]+=1
    assert files==(3648 if w==50 else 2304)
    assert sum(changes.values())==counts['prior_inspect']-counts['now_inspect']
    return dict(episodes=files,decisions=total,matched=total,skipped_by_reason=changes,outcomes=outcome,**counts)
if __name__=='__main__':
    with patch.object(np,'save',lambda *a:None):
        result={w:compare(w,G/f'handoff{i}/style-selection159') for w,i in [(100,174),(50,170)]}
    print(result,flush=True)
    (A/'match182.json').write_text(json.dumps(result,indent=1))
