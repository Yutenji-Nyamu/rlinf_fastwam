"""GAR follow extension. Two unstyled controls per shared image. Independent, valid 50-step windows."""
from pathlib import Path
import numpy as np
import json,os,sys,hashlib,zipfile,statistics
H=Path(__file__).resolve().parent
F=H/'frames152'
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def main():
    from follow154 import plan,records
    from refine154 import plan as repair
    dst=H/'follow-bank154'
    dst.mkdir(exist_ok=True)
    items=[]
    ledger=[]
    for row,stage in records():
        name=f"{row['seed']}-{stage}"
        d=H/'follow154'
        first=json.loads((d/(name+'.json')).read_bytes())
        r=first
        if not first['valid']:
            d=H/'refine154'
            r=json.loads((d/(name+'.json')).read_bytes())
        mid=d/(name+'.attempt2')
        ledger.append(dict(first=first,second=json.loads(mid.read_bytes())if mid.exists()else None,selected=r))
        if not r['valid']:continue
        assert all(y[1]and y[2]for y in r['attempts'][-1][-1])
        t,col,target,tapes=(plan if first['valid']else repair)(row,stage,r['attempts'][-1][0])
        assert (col,t)==(r['offset'],r['start'])
        with np.load(d/(name+'.npz'))as ar:
            rgb,pre,y,mask=[ar[n]for n in ['rgb','state','actions','mask']]
        assert np.array_equal(tapes[0][:t],tapes[1][:t])
        assert np.array_equal(pre,np.load(F/(r['key']+'-q.npy'),mmap_mode='r')[t])
        assert np.array_equal(rgb,np.load(F/(r['key']+'-rgb.npy'),mmap_mode='r')[row['starts'].index(t)])
        assert y.shape==(2,r['steps'],14) and np.all(np.isfinite(y))
        assert np.array_equal(np.flatnonzero(mask.any(1))+1,r['events'])
        assert np.any(y[0][mask]!=y[1][mask])
        dest=dst/(name+'.npz')
        np.savez_compressed(dest,rgb=rgb,state=pre,actions=y,mask=mask,commands_a=tapes[0],commands_b=tapes[1])
        items.append(dict(r,sha256=digest(dest),refined=not first['valid']))
    assert len(ledger)==93 and len(set(x['name'] for x in items))==len(items)
    body=json.dumps(dict(version=154,base=24784,base_hash=digest(F/'manifest.json'),count=2*len(items),pairs=items),ensure_ascii=False)
    (dst/'manifest.json').write_text(body)
    (dst/'trials.json').write_text(json.dumps(ledger))
    def describe(stage):
        rows=[x for x in items if x['stage']==stage]
        return dict(n=len(rows),goal_deg=round(statistics.median(x['goal_deg']for x in rows),2),steps=statistics.median(x['affected']for x in rows))
    desc={k:describe(k)for k in ('grasp','handle','carry','place','retreat')}
    (dst/'README.md').write_text("""# GAR follow 154

Increment for GAR 149 + GAR 152. Each pair begins with the same observation, 14-D state, text and goal mask. Read the goal values from the selected branch of actions at mask. Predict the whole selected branch. Index arms independently. No style prompt or branch label. Each full command tape passed both the original task check and another 200 simulation ticks. Cameras are head, left wrist and right wrist at the common prefix. Training uses only the corresponding pre-action observation and up to 50 post-action targets, respecting the recorded handback. commands_a/b are complete replay tapes, not observations.

Use manifest.json for provenance, trials.json for rejected variants and retries. Put the unzipped directory follow-bank154 next to frames152. The existing 50k to 80k continuation uses the original release. Use the follow adapter only for a separate training run. Evaluation scenes overlap with the training initializations.
""")
    archive=H/'GAR154-follow.zip'
    with zipfile.ZipFile(archive,'w',8)as z:
        for x in items:z.write(dst/(x['name']+'.npz'),'follow-bank154/'+x['name']+'.npz')
        for fn in ('README.md','manifest.json','trials.json'):z.write(dst/fn,'follow-bank154/'+fn)
    with zipfile.ZipFile(archive) as z:assert not z.testzip()
    report=dict(file=archive.name,sha256=digest(archive),size=archive.stat().st_size,summary=desc,
        selected=len(items),first_pass=sum(x['first']['valid']for x in ledger),starts=2*len(items),
        total=24784+2*len(items),rows=[{k:x[k]for k in ('name','stage','seed','start','steps','events','goal_deg','affected','refined')}for x in items])
    (H/'follow-pool154.json').write_text(json.dumps(report,indent=1))
    print(desc,report['starts'],report['total'],flush=True)
if __name__=='__main__':
    if sys.argv[1]=='check':
        import runmaterial147 as host
        host.env['PYTHONPATH']=str(H.parent/'eval152')+':'+host.env['PYTHONPATH']
        sys.exit(host.call('pool154.py','pack'))
    main()
