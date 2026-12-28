"""Read receipts only. Report prefill, hot probes, interrupted training and transfer costs separately."""
from pathlib import Path
import argparse,json,statistics

def read(p):
    return json.loads(p.read_bytes())

def xlog(folder,limit,batch):
    # Training logs are sampled once per 25 updates. Validate save files before reporting a rate.
    saved=read(folder/'run/latest.json')
    step=saved['step']
    assert step>=limit and step%500==0
    for k in ['step','optimizer']:
        assert (folder/f'run/{k}-{step:06d}.pt').stat().st_size==saved[k+'_bytes']
    rows=[]
    for line in (folder/'run/train.jsonl').read_text().splitlines():
        if not line.endswith('}'):continue
        row=json.loads(line)
        if row['step']>limit:break
        rows.append(row)
    assert [k['step'] for k in rows]==list(range(25,limit+1,25))
    assert all(k['global_batch']==batch for k in rows)
    ends=[r for i,r in enumerate(rows) if i+1==len(rows) or rows[i+1]['elapsed']<r['elapsed']]
    assert all(k['step']%500==0 for k in ends)
    seconds=sum(k['elapsed'] for k in ends)
    return dict(batch=batch,steps=limit,seconds=seconds,windows_per_second=batch*limit/seconds,
                segment_ends=[k['step']for k in ends],peak_gib=max(k['peak_GiB'] for k in rows),
                sampled_median_sec=statistics.median(k['seconds'] for k in rows))

def main():
    a=argparse.ArgumentParser()
    a.add_argument('home',type=Path,help='handoff182')
    h=a.parse_args().home
    parts=[read(h/f'joint/completed{i}.json')for i in range(30)]
    assert parts[0]['at']==0 and parts[-1]['stop']==200000
    assert all(x['stop']==y['at']for x,y in zip(parts,parts[1:]))
    train=sum(d['wall'] for d in parts)
    obs=dict(pi182=dict(batch=32,steps=200000,training_seconds=train,windows_per_second=6400000/train,
                       prefill_seconds=sum(d['prefill']for d in parts)),
             x64=xlog(h/'x185',3000,64),x128=xlog(h/'x185b128',500,128))
    folder=h/'x185b128'
    step=read(folder/'run/latest.json')['step']
    if step>=1000:
        current=xlog(folder,step,128)
        previous=xlog(folder,step-500,128)
        sec=current['seconds']-previous['seconds']
        current.update(last500_seconds=sec,last500_wps=64000/sec)
        obs['x128_through_save']=current
    for k in ('probe','joint-probe','pair-warm'):
        path=h/f'pi185/{k}.json'
        if not path.exists():continue
        info=read(path)
        if k=='pair-warm':
            cold,hot=info['tests']
            assert info['native_first_microbatch'] and hot['warm_batches']==[23,23]
            assert hot['initial']==hot['entries'] and hot['writes']==[0,0]
            obs['pi_joint_warm']=hot['windows_sec']
            obs['cross_model_wps_ratio']=obs['x128']['windows_per_second']/hot['windows_sec']
            obs['max_loss_difference']=info['peak_loss_difference']
        else:obs[k]=info['windows_sec']
    print(json.dumps(obs,indent=2))
if __name__=='__main__':main()
