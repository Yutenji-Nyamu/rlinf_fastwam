"""Summarise wall time and the measured inner stages, holding the scene list fixed."""
from pathlib import Path
import json,statistics,time
import numpy as np
R=Path(__file__).resolve().parent
U=R.parents[1]/'handoff182/astra187/v2/serial187'
load=lambda p:json.loads(p.read_bytes())
def run():
    result=load(R/'performance16.json')
    folder=U/'lanes16parts'
    runs=load(folder/'status.json')
    t0=runs['start']
    rules=U/'benchmark16'
    result['setup_from_first_control']=round(t0-min((rules/f'control{j}.json').stat().st_mtime for j in (5,6)),3)
    result['setup_plus_replay']=round(result['setup_from_first_control']+result['new']['wall'],3)
    keys=load(U/'test-keys.json')
    assert len(keys)==len(set(keys))==24
    assert result['new']['inputs']==result['new']['scores']==result['new']['exact']==24
    parts=[]
    for name in ('lanes10resident','lanes16parts'):
        state=load(U/name/'status.json')
        assert set(keys)==set(k['key']for k in state['completed'])
        t=state['start']
        parts.append(dict(name=name,seconds_to_first_done=round(min((U/name/key/'result.json').stat().st_mtime-t for key in keys),2),
            seconds_to_last_done=round(max((U/name/key/'result.json').stat().st_mtime-t for key in keys),2),
            elapsed_per_case=round(load(U/name/'totals.json')['wall']/24,2),
            n=len(state['completed']),calls=sum(k['calls']for k in state['completed'])))
    result['per_wave']=parts
    result['setup_metric']='From first policy control file to batch entry. Excludes earlier checkpoint validation.'
    return result
if __name__=='__main__':print(json.dumps(run()))
