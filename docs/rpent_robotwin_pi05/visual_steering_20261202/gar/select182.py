"""Build a catalog of full episodes, including groups with a real shared prefix and distinct targets."""
from world182 import *
from collections import Counter,defaultdict
import hashlib
from itertools import groupby
C=A/'candidate'
STYLES=('fast','careful','lift_high')
RECOVERY=('early_close','missed_close','second_try','rescue')
def trajectory(r):
    if r.get('carry') in ('inward_late','r82_late','r112_late','r65_late'):
        return A/'carry182'/r['carry']/(r['key']+'.npz')
    return (root(r['t'],r['i'])/'base.npz' if r['mode']=='original_order' else C/(r['key']+'.npz'))
def events(q,t):
    out=set()
    for d in (0,7):
        x=q[:,d+6]
        hits=np.flatnonzero(abs(np.diff(x))>.002)+1
        if not len(hits):continue
        for span in np.split(hits,np.where(np.diff(hits)>1)[0]+1):
            a,b=int(span[0]),int(span[-1])
            if abs(x[b]-x[a-1])<=.18:continue
            kind='release' if x[b]>x[a-1] else 'grasp'
            if a>18:out.add(('approach_'+kind,a-18,d))
            out.add((kind+'_pose',max(1,a-1),d))
            out.add((kind,b,d+6))
            if kind=='grasp' and b+15<len(q):out.add(('depart',b+15,d))
        out.add(('finish',len(q)-1,d))
    return sorted(out,key=lambda u:(u[1],u[2],u[0]))
def common(acts):
    n=min(map(len,acts))
    return min((np.flatnonzero(np.r_[(a[:n]!=acts[0][:n]).any(1),True])[0]for a in acts))
def schedule(t):
    data=defaultdict(list);groups=defaultdict(list)
    for p in sorted(C.glob(f'{t}-*.json')):
        r=read(p)
        if r['valid']:data[r['i'],r['mode']].append(r)
    out=[];notes=[];seen=set()
    def admit(r,y,tag=''):
        r=dict(r)
        style=r['style'];q=y['q']
        assert len(q)==r['n']+1 and r['success'] and r['stable'] and r['info_ok']
        key=hashlib.sha256(y['act'].tobytes()).hexdigest()
        if (r['seed'],key) in seen:return False
        seen.add((r['seed'],key))
        meta=read(root(t,r['i'])/'meta.json')
        r.update(text=meta['text'],episode=r['i'],task=tasks[t],stop=r['n'],control=key,events=events(q,t),tag=tag or r['mode'])
        assert 0<=r['cut']<r['n']
        if r.get('goal'):
            assert 0<r['goal']<=r['n']
            if r['style']!='lift_high':
                r['events'].append((tag or r['mode'],r['goal'],r['col']))
        out.append(r);return True
    for i in range(50):
        meta=read(root(t,i)/'meta.json')
        for mode in STYLES+RECOVERY:
            a=sorted(data[i,mode],key=lambda x:abs(1.-x['scale']))
            if not a:continue
            r=dict(a[0]);r.update(style=mode if mode in STYLES else 'recovery')
            if mode=='fast' and r['n']>read(root(t,i)/'test.json')['n']-10:continue
            if mode=='careful' and r['n']<read(root(t,i)/'test.json')['n']+9:continue
            with np.load(trajectory(r))as y:admit(r,y)
        for mode in ('wrist','receive','altitude','detour','order'):
            bunch=data[i,mode]
            if mode=='order':
                if t==3 and data[i,'reverse']:
                    reverse=max(data[i,'reverse'],key=lambda x:x['release_L_minus_R'])
                    ref=dict(read(root(t,i)/'test.json'),mode='original_order',key=f'{t}-{i:02}-original_order',cut=0,
                             col=reverse['col'],goal=reverse['goal'],scale=0.)
                    bunch=[ref,reverse]
                if t==4 and data[i,'tea_first'] and data[i,'scanner_first']:
                    first=data[i,'tea_first'][0]
                    bunch=[first,dict(data[i,'scanner_first'][0],goal=first['goal'],col=first['col'])]
            if len(bunch)<2:continue
            bunch=sorted(bunch,key=lambda x:x['scale'])
            if len({(r['goal'],r['col'])for r in bunch})>1:raise ValueError(bunch)
            bundle=[];records=[];goals=[]
            for r in bunch:
                with np.load(trajectory(r))as y:
                    goal=y['q'][r['goal'],r['col']:r['col']+6]
                    if any(np.max(np.abs(z-goal))<np.deg2rad(1.)for z in goals):continue
                    goals.append(goal);bundle.append(r);records.append(dict(y))
            if len(bundle)<2:continue
            split=int(common([y['act']for y in records]))
            target=bundle[0]['goal']
            spread=float(np.rad2deg(np.ptp(goals,axis=0).max()))
            if split>=target or spread<2:continue
            assert all(np.array_equal(y['q'][:split+1],records[0]['q'][:split+1])and
                       np.array_equal(y['w'][:split+1],records[0]['w'][:split+1])for y in records)
            group=f'{t}-{i:02}-{mode}'
            valid=[]
            for r,y in zip(bundle,records):
                item=dict(r,style='follow',group=group,common=split,focus=[max(0,target-160),split],goals=[target])
                if admit(item,y,mode):valid.append(item['key'])
            if len(valid)<2:raise ValueError(('degenerate',group,valid))
            notes.append(dict(group=group,mode=mode,keys=valid,deg=round(spread,2),split=split,target=target))
    return out,notes
def main(dest):
    items=[];groups=[];report=[]
    for t in range(1,5):
        out,notes=schedule(t)
        r=dict(t=t,task=tasks[t],episodes=len(out),roles=Counter(x['style']for x in out),
              modes=Counter(x['mode']for x in out),groups=Counter(x['mode']for x in notes),
              n=sum(x['n']for x in out),starts=sum(x['n']-x['cut']for x in out))
        report.append(r);items+=out;groups+=notes;print(r,flush=True)
    assert len(items)==len(set(x['key']for x in items))
    write(A/dest,dict(items=items,groups=groups,report=report))
if __name__=='__main__':main(sys.argv[1])
