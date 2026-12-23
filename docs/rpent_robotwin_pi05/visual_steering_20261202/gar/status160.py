"""Compare early smoke, production selection, data collection, and anonymous release. Read only."""
import json
from pathlib import Path
from status159 import report as old,r,M,G,D,W
def report():
    res=old()
    proof=r(G/'handoff160/decision.json')
    deploy=r(M/'queue159.json')
    measured=proof.get('trials',[])
    res.update(tested=proof.get('choice'),prioritized=deploy.get('selected'),
               hot_windows_s=[round(t['samples_s'],2)for t in measured if t.get('ok')],
               production_smoke=bool(r(W/'production-probe-32-12.json')))
    if (D/'started').exists() and not res['paired'] and not res['failed']:
        res.update(phase=r(D/'handoff.json').get('phase'))
    actions=r(M/'motion160.json').get('files',{})
    volumes=r(M/'public159.json').get('files',{})
    res['action_package']=actions.get('GAR159-actions.zip',{}).get('anonymous',False)
    res['public_rgb_verified']=sum(int(x.endswith('.zip')and rec['anonymous']) for x,rec in volumes.items())
    res['public_rgb_total']=53
    res['publication']=bool(res['publication'] and res['public_rgb_verified']==53 and res['action_package'])
    return res
if __name__=='__main__':print(json.dumps(report(),ensure_ascii=False))
