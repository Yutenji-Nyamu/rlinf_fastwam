"""Admit only physically successful, settled, prefix-identical recovery candidates."""
from pathlib import Path
import sys, os, json, collections, hashlib
import numpy as np
from capture import D,M,read,write

def build():
    catalog=read(D/'fail.json')
    items=[];stats=[];seen=set()
    for row in catalog['rows']:
        k=row['key'];base=D/'candidate'
        file=base/(k+'.json')
        info=read(file) if file.is_file() else {}
        r=info.get('row');trials=info.get('tries',[])
        audit=dict(row,attempted=file.is_file(),trials=len(trials),accepted=bool(r),
                  tests=[dict(mode=x['mode'],cut=x['cut'],success=x['ok'],stable=x['stable']) for x in trials])
        if r:
            assert r['t']==row['t'] and r['seed']==row['seed'] and r['control'] not in seen
            seen.add(r['control'])
            assert r['valid'] and r['success'] and r['stable'] and r['cut']>0 and r['n']>r['cut']
            assert trials[-1]['ok'] and trials[-1]['stable'] and trials[-1]['error']<1e-5
            origin=D.parent/'joint/scores/180000'/str(r['t'])/'5'/str(r['seed'])
            assert not read(origin/'result.json')['success']
            with np.load(base/(k+'.npz'))as x,np.load(origin/'tape.npz')as old:
                a=x['act'];n=r['n'];cut=r['cut']
                assert np.array_equal(a[:cut],old['commands'][:cut])
                assert a.shape==(n,14) and x['q'].shape==(n+1,14) and len(x['w'])==n+1
                assert np.isfinite(a).all() and np.isfinite(x['q']).all()
                assert hashlib.sha256(a.tobytes()).hexdigest()==r['control']
                assert abs(x['q'][:cut+1]-old['states'][:cut+1,:14]).max()<1e-5
            audit.update(mode_teacher=r['mode'],cut=r['cut'],n=r['n'],control=r['control'],
                         ref=r['ref'],prefix_error=trials[-1]['error'])
            items.append(r)
        stats.append(audit)
    return dict(weight=180000,channel=5,tasks=catalog['tasks'],failure_count=len(stats),
            finished=sum(r['attempted'] for r in stats),trials=sum(r['trials']for r in stats),
            eligible=len(items),steps=sum(r['n']for r in items),starts=sum(r['n']-r['cut']for r in items),
            modes=collections.Counter(r['mode']for r in items),by_task=dict(collections.Counter(r['task']for r in items)),rows=stats),items

def main():
    summary,items=build()
    print({k:v for k,v in summary.items() if k not in ['tasks','rows']})
    write(D/'progress.json',summary)
    if '--freeze'in sys.argv:
        assert items and summary['failure_count']==summary['finished']
        for path in D.glob('*.pid'):
            f=Path('/proc')/path.read_text().strip()/'cmdline'
            if f.is_file() and str(Path(__file__).resolve().parent).encode() in f.read_bytes():raise RuntimeError('workers still active')
        dst=D/'frozen.json'
        if dst.exists():assert read(dst)['items']==items
        else:write(dst,dict(weight=180000,channel=5,items=items))
        write(D/'evidence.json',summary)
if __name__=='__main__':main()
