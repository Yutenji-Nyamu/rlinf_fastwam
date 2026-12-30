"""Paired scoring only. No inference. Same target step and +/-5 at a common eligible set."""
from pathlib import Path
import sys
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'xlong186/follow187'))
from exposure import *
from evalfollow import pose,decode,gain
def score():
    fk=FK()
    rows=[]
    with np.load(D.parents[2]/'joint/follow/180000.npz') as pi, np.load(D/'eval/step-050000/follow/raw.npz') as x:
        for ref,j,arm,rgb,state,paths in cases('joint'):
            if 'order' in ref['stage']:continue
            name=ref['name'];hand=ref['col']//7
            n=min(map(len,paths.values()))
            def delta(a):return pose(a[1][:n],hand)[0]-pose(a[0][:n],hand)[0]
            target=delta([fk.ee(paths[i]) for i in (0,1)])
            norm=np.linalg.norm(target[j])
            if norm<.01:continue
            labels={int(i):name+'-'+str(i)for i in paths if i in (0,1)}
            keys=[labels[0],labels[1]]
            joint=[pi[k].copy()for k in keys]
            dp=delta([fk.ee(v) for v in joint])
            dx=delta([decode(x[k][None]).reshape(160,16)for k in keys])
            assert 0<=j<n
            raw=paths[1][j,arm]-paths[0][j,arm]
            realized=joint[1][j,arm]-joint[0][j,arm]
            # In joint space pi = g-v. Compare residual difference with the true goal change.
            correction=float(np.linalg.norm(realized-raw)/np.linalg.norm(raw))
            def measure(x,d):
                return [round(float(np.linalg.norm(d)*1000),4),round(gain(x,d),7),round(float(gain(x,d)*np.linalg.norm(d)*1000),5)]
            result=dict(name=name,j=j+1,corr=correction)
            for lag in (0,-1,1,-5,5,-10,10):
                i=j+lag
                if i not in range(n)or np.linalg.norm(target[i])<.01:continue
                result[str(lag)]=[measure(dp[i],target[i]),measure(dx[i],target[i])]
            rows.append(result)
    stats={}
    for k in map(str,[0,-1,1,-5,5,-10,10]):
        vals=np.array([r[k]for r in rows if k in r])
        stats[k]=dict(n=len(vals),over=(vals[:,:,1]>=.5).sum(0).tolist(),median=np.median(vals,0).round(6).tolist())
    summary=dict(lags=stats,median_delta=float(np.median([r['corr']for r in rows])),sample=next(r for r in rows if r['name']=='234-carry-far'))
    assert stats['0']['n']==450 and stats['0']['over']==[339,0]
    (R/'response-lags.json').write_text(json.dumps(summary,indent=2))
    print(summary)
if __name__=='__main__':score()
