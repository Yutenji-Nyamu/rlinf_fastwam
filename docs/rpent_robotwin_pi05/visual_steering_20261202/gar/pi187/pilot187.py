
from pathlib import Path
from pool187 import *
def proof(label):
    refs,_=select()
    trials=[]
    for src in sorted((U/label).glob('*-pi/result.json')):
        k=src.parent.name
        r=w.read(src);h=r['history']
        assert k in refs and r['protocol']=='bounded187' and len(h)==r['calls']<=8
        starts=collections.Counter(a['start']for a in h)
        assert list(starts)==list(range(0,r['steps'],160))and max(starts.values())<=3
        assert all(a['answer']['protocol']=='bounded187'for a in h)
        before=w.read(refs[k]/'result.json')
        trials.append(dict(key=k,ok=r['success'],old=before['success'],steps=r['steps'],calls=len(h),
           starts=starts,reviews=[a['next']for a in h],applied=[a['commit']['status']for a in h],
           adjusted=sum(len(a['commit']['adjusted'])for a in h),rejected=sum(len(a['commit']['rejected'])for a in h),
           old_calls=before['calls'],inputs=sum(a['answer']['usage']['input_tokens']for a in h)))
    w.save(U/label/'proof.json',trials)
    print(now(),trials,flush=True)
    return trials
def main():
    # No mixed tasks or overlap with the one-pass run.
    while not (U/'formal10/totals.json').exists():time.sleep(2)
    for _ in range(25):
        refs,left=select()
        if not left:break
        time.sleep(1)
    if left:raise SystemExit('missing official cases: '+str(left))
    assert len(refs)==240
    print('onepass complete',now(),flush=True)
    keys=['1-70-pi','2-129-pi','0-53-pi']
    k2=[]
    for t in [3,4,0,1,2]:
        opts=[k for k in refs if k.startswith(str(t)+'-')and k not in keys]
        def count(k):
            r=w.read(refs[k]/'result.json')
            bad=sum(len(h['commit']['rejected']) for h in r['history'])
            return -bad,not r['success'],k
        k2.append(min(opts,key=count))
    keys+=k2
    assert set(keys)<=refs.keys()
    label='bound8'
    run_batch(label,keys,8,'budget')
    rows=proof(label)
    assert len(rows)==len(keys)
if __name__=='__main__':main()
