"""Count action supervision, observed starts and identical-prefix window choices independently."""
import json,statistics as st
from pathlib import Path
import numpy as np
from switch155 import M,read,write
D=M/'follow-bank154'
def main():
    styles={};expanded={};cases={}
    old={r['key']:r for r in read(M/'frames152/manifest.json')}
    for name in ('fast','careful','lift_high'):
        rows=[r for r in read(M/'frames155/manifest.json')if r['style']==name]
        assert len(rows)==34
        coverage=[];gaps=[];near=[];before=[];length=[];slots=[];total=0
        for r in rows:
            n=r['stop'];a=np.array(r['starts'])
            assert n==r['n'] and np.array_equal(a,np.rint(np.linspace(0,n-1,40)).astype(int))
            mask=((np.arange(n)-a[:,None])>=0)&((np.arange(n)-a[:,None])<50)
            coverage+=list(map(int,mask.sum(0)));gaps.extend(np.diff(a).tolist());length.append(n)
            for ev in ['close','grab','release']:
                t=r['events'][ev][0]-1
                if not 0<=t<n:continue
                near.append(int(t-max(i for i in a if i<=t)))
                before.append(int(t in a))
                if t not in a:slots.append([r['seed'],int(t)])
            total+=int(mask.sum())
            if r['seed']==0:cases[name]=dict(n=n,starts=a.tolist(),events=r['events'])
        styles[name]=dict(actions=len(coverage),covered=sum(k>0 for k in coverage),observations=len(length)*40,
             median_length=st.median(length),gap=[min(gaps),st.median(gaps),max(gaps)],median_supervision=st.median(coverage),
             total_supervised=total,critical=len(before),on_event=sum(before),max_lag=max(near),additional=len(slots))
    for r in read(D/'manifest.json')['pairs']:
        with np.load(D/(r['name']+'.npz')) as z:
            a,b=z['commands_a'],z['commands_b']
        n=min(len(a),len(b));diff=np.nonzero((a[:n]!=b[:n]).any(1))[0]
        d=int(diff[0])
        base=old[r['key']];l=r['start'];target=l+r['events'][0]-1
        assert 0<=l<=d<=target and target-l<50
        earliest=max(0,target-49,base.get('cut',0))
        valid=list(range(earliest,d+1))
        assert l in valid
        cached=sorted(set(valid).intersection(base['starts']))
        assert l in cached
        expanded[r['name']]=dict(stage=r['stage'],at=l,first_changed=d,guide=target,earliest=earliest,possible=len(valid),existing=cached,
            window=r['steps'],lengths=[len(a),len(b)],same_length=len(a)==len(b),degrees=round(r['goal_deg'],3))
    summary={}
    for name in ('grasp','handle','carry','place','retreat'):
        v=[x for x in expanded.values()if x['stage']==name]
        summary[name]=dict(pairs=len(v),equal_length=sum(x['same_length']for x in v),
                possible=sum(x['possible']for x in v),existing=sum(len(x['existing'])for x in v),
                up_to_3=sum(min(3,x['possible']) for x in v),capped_images=sum(min(3,len(x['existing'])) for x in v),
                min_window=min(x['window']for x in v),full_window=sum(x['window']==50 for x in v))
    print(styles,summary,flush=True)
    write(M/'coverage157.json',dict(styles=styles,example=cases,summary=summary,follow=expanded))
if __name__=='__main__':main()
