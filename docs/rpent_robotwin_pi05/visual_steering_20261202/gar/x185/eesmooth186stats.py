"""Summarize recorded X-VLA tapes and CPU replay receipts; no simulation needed.

Run with a sweep directory, or with the published eesmooth186.json to verify it.
"""
import json
import sys
from pathlib import Path
from statistics import median
from collections import Counter

MODES=('native','dense','pchip','batch','raw')

def load(src,partial=False):
    if src.is_file():
        return json.loads(src.read_text(encoding='utf8'))['cases']
    rows=[]
    for file in sorted(src.glob('[0-4]-*.json')):
        row=json.loads(file.read_bytes())
        q=src/'raw'/file.name
        if not q.exists():
            if partial:continue
            raise FileNotFoundError(q)
        raw=json.loads(q.read_bytes())
        assert raw.pop('clipped_sha256')==row['batch']['qpos_sha256']
        assert raw.pop('seed')==row['seed'] and raw.pop('t')==row['t']
        row['raw']=raw
        rows.append(row)
    return rows

def compare(rows,a,b,flag='ok'):
    ct=Counter((r[a][flag],r[b][flag])for r in rows)
    return dict(saved=ct[False,True],lost=ct[True,False],same_ok=ct[True,True],same_fail=ct[False,False])

def stats(rows):
    n=sum(r['steps']for r in rows)
    out=dict(count=len(rows),steps=n,init_error_max=max(r[m]['error'] for r in rows for m in ('pchip','batch','raw')))
    for m in MODES:
        x=[r[m]for r in rows]
        z=dict(ok=sum(c['ok']for c in x),stable=sum(c['stable']for c in x))
        if m=='native':
            z.update(exec_ms_step=1000*sum(c['execution_s']for c in x)/n)
        else:
            z.update(exec_steps=sum(c['n']for c in x),
                     ik_ms_step=1000*sum(c['ik_s']for c in x)/n,
                     ik_ms_160=160000*sum(c['ik_s']for c in x)/n,
                     versus_native=compare(rows,'native',m),
                     versus_native_stable=compare(rows,'native',m,'stable'))
            if m!='dense':
                z.update(physics_with_ik_ms_step=1000*sum(c['physics_s']+c['ik_s']for c in x)/z['exec_steps'],
                         versus_dense=compare(rows,'dense',m))
            if m!='raw':
                z.update(median_mm95=median(c['mm95']for c in x),
                         median_deg95=median(c['deg95']for c in x),
                         median_ddq=median(c['ddq_rms']for c in x))
            else:
                z.update(versus_batch=compare(rows,'batch',m),
                         versus_batch_stable=compare(rows,'batch',m,'stable'))
        out[m]=z
    return out

def summary(rows,partial=False):
    if not partial:
        assert len(rows)==len({(r['t'],r['seed'])for r in rows})==240
        assert all(sum(r['t']==t for r in rows)==48 for t in range(5))
    by_task=[stats([r for r in rows if r['t']==t]) for t in range(5)if any(r['t']==t for r in rows)]
    return dict(protocol='native X fixed 30-step source, offline 160-step blocks, qpos replay, +200 settle on success',
                all=stats(rows),by_task=by_task,cases=rows)

if __name__=='__main__':
    src=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name('eesmooth186.json')
    result=summary(load(src))
    if src.is_file():
        assert result==json.loads(src.read_text(encoding='utf8'))
    if len(sys.argv)>2:
        Path(sys.argv[2]).write_text(json.dumps(result,ensure_ascii=False,separators=(',',':'))+'\n',encoding='utf8')
    print(json.dumps(result['all'],indent=2))
