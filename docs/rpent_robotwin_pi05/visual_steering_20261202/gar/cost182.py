"""Audit old drawer scores and throughput-check without running models or modifying any rollout."""
from pathlib import Path
from statistics import median
import json,re
def read(p):
    return json.loads(p.read_bytes())
def lines(p):
    return [json.loads(x) for x in p.read_text().splitlines() if x]
def first(p):
    return lines(p/'reaction.jsonl')[0]['decision']['cpu_s']
def measure(g):
    old=g/'handoff174/style-selection159'
    original=next((old/'rollouts').glob('style5-*-90000-*/formal/A'))
    base=read(old/'runtime-global_step_90000/verified.json')
    d=g/'handoff182/throughput-check'
    assert read(d/'model.json')['name']=='global_step_90000'
    result=dict(old_full={k:base[k]for k in ('load_s','rollout_s','total_s')})
    def trial(n):
        group=d/f'lanes-{n}'
        root=group/'0/5'
        wave,=group.glob('clients-0-*')
        order={}
        for logfile in wave.glob('[56]-*.log'):
            starts=re.findall(r'^start (\d+) 0 (\d+) 5 ',logfile.read_text(errors='replace'),re.M)
            for j,(ix,seed) in enumerate(starts):
                assert int(seed) not in order
                order[int(seed)]=j+1
        data={}
        for i,pos in order.items():
            f=root/str(i)
            r=read(f/'result.json')
            o=original/f'seed-{i}'
            s=read(o/'result.json')
            assert r['scenes']==s['language_protocol'] and r['text']==s['goal']
            assert r['seed']==s['seed']==i and r['channel']==5 and r['limit']==700
            assert r['events'][0]['request']['noise_seed']==lines(o/'chunks.jsonl')[0]['noise_seed']
            assert r['success'] or r['steps']==r['limit']
            data[i]=dict(index=pos,success=r['success'],steps=r['steps'],calls=len(r['calls']),hashes=r['hashes'],
                         first_review=first(f),**{k:r[k] for k in ('wall','pixels_s','execution_s','preview_s','policy_s','reset_s')})
        assert len(data)==48 and sum(z['index']==1 for z in data.values())==n
        return data
    a,b=trial(16),trial(24)
    assert a.keys()==b.keys()
    assert all(a[i][k]==b[i][k] for i in a for k in ('hashes','steps','success','calls'))
    same=[read(original/f'seed-{i}'/'result.json')for i in a]
    result['old48']=dict(success=sum(x['native_success'] for x in same),steps=sum(x['steps'] for x in same),calls=sum(x['calls'] for x in same))
    for n,rows in [(16,a),(24,b)]:
        v=list(rows.values())
        p=read(d/f'lanes-{n}/0/profile.json')
        med=lambda pool:round(median(x['first_review'] for x in pool),3)
        components=['preview_s','pixels_s','execution_s','policy_s','reset_s','wall']
        result[str(n)]=dict(elapsed=p['wall'],steps=sum(x['steps'] for x in v),calls=sum(x['calls']for x in v),
                            success=sum(x['success']for x in v),failed_steps=sum(x['steps'] for x in v if not x['success']),
                            first_job=med(x for x in v if x['index']==1),later_job=med(x for x in v if x['index']>1),
                            worker_seconds={k:round(sum(x[k]for x in v),2) for k in components})
    crossed=sorted(i for i in a if a[i]['index']>1 and b[i]['index']==1)
    result['cold_difference']=dict(seeds=crossed,later_16=med(a[i] for i in crossed),first_24=med(b[i] for i in crossed))
    reload=g/'handoff182/task-probe/reload'
    pictures={}
    for i in [0,8]:
        data=[read(reload/path/'0/5'/str(i)/'result.json') for path in ('','1','2')]
        assert all(x['hashes']==data[0]['hashes'] for x in data)
        pictures[i]=[round(x['pixels_s'],2)for x in data]
    result['repeated_same_normal_pixels_s']=pictures
    return result

if __name__=='__main__':
    import sys
    print(json.dumps(measure(Path(sys.argv[1])),indent=1))
