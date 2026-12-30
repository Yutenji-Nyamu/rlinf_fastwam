"""Summarize a single GAR training run, without exporting any host paths or process identifiers."""
from volumes187 import *
import statistics as st, numpy as np
def performance():
    raw=[json.loads(l)for l in (R/'watch187.jsonl').read_text().splitlines() if l.startswith('{') and l.endswith('}')]
    ranks=[read(p)for p in sorted(job.glob('train143-?.json'))]
    assert len(ranks)==2
    curr=sorted(job.glob('launches/*/driver.log'))[-1].read_text(errors='replace')
    actual={int(k):[float(t),float(norm),float(loss)] for k,t,norm,loss in re.findall(r'(\d+)/4000\s+\[.*?time/step=([0-9.e+-]+).*?train/grad_norm=([0-9.e+-]+).*?train/loss=([0-9.e+-]+)',curr)}
    def block(a,b):
        rows=[actual[i]for i in range(a,b+1)if i in actual]
        if not rows:return None
        d=np.array(rows)
        return dict(range=[a,b],n=len(d),mean_s=round(d[:,0].mean(),5),p50=round(float(np.median(d[:,0])),4),
                    p95=round(float(np.percentile(d[:,0],95)),4),wps=round(64/d[:,0].mean(),2),
                    grad_norm=round(d[:,1].mean(),5),total_loss=round(d[:,2].mean(),6))
    def stats(z):
        ts=[s['device']for s in z]
        return dict(samples=len(ts),peak_mib=[max(a[i][1]for a in ts)for i in range(2)],
            mean_util=[round(st.mean(a[i][2]for a in ts),2) for i in range(2)],host_available_min=min(s['host_avail_gib']for s in z))
    active=[z for z in raw if z['phase']=='run' and z.get('step') and 100<=min(z['step'])<500]
    ckpt=job/'checkpoints/global_step_500'
    proof=dict()
    if (job/'retention118.json').exists():
        rec=read(job/'retention118.json')
        proof=dict(latest=rec['latest'],full=rec['full'],scoring=rec['evaluation'],pending=rec['pending'])
        if (ckpt/'size_complete.json').exists():
            proof.update(bytes=sum(p.stat().st_size for p in ckpt.rglob('*') if p.is_file()),
                    weights=(ckpt/'actor/model_state_dict/full_weights.pt').stat().st_size,complete=True)
    fg=read(R.parent/'five182/foreground.json')
    observed=[list(t.values())for t in [v['measured']for v in raw] if t]
    out=dict(at=time.strftime('%F %T'),last_log_step=max(actual)if actual else None,steps=[a['step']for a in ranks],
        fill_seconds=fg.get('fill_s'),part=fg['part'],phase=fg['phase'],train=stats(active),fill=stats([a for a in raw if a['phase']=='fill']),
        cache=[{k:r['cache'][k]for k in ('recent_hits','recent_batches','conflicts','peer_misses','entries')}for r in ranks],
        ranges=[block(a,b) for a,b in [(2,100),(101,200),(201,300),(301,400),(401,499),(101,499)]],
        check=proof,slow_seen=sum(any(k.strip('/')=='data2'for k in m)for t in observed for m in t),
        full_maps=sum(len(t)==2 and min(m['teacher_maps']for m in t)==784 for t in observed),
        first=raw[0]['at'],last=raw[-1]['at'],available_gib=sample()['available_gib'])
    return out
if __name__=='__main__':print(json.dumps(performance()))
