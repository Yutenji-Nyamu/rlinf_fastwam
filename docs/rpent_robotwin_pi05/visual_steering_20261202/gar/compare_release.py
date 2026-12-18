"""Factor the choice of solver and opening rule, hold prefix states and commands fixed."""
from pathlib import Path
import json,sys
import numpy as np

def main(base):
    def read(name):
        return json.loads((base/f'g106_{name}.json').read_bytes())
    def index(rows, mode):
        return {k.split('-')[0]:x for k,x in rows.items() if k.endswith('-'+mode)}
    first=index(read('delayed'),'delayed')
    fixed=index(read('clockmatch'),'clock')
    online_clock=read('clock')
    online={**read('live'),**read('others')}
    assert set(fixed)==set(first) and set(online)==set(online_clock) and len(online)==10
    def stats(item):
        assert item['prefix_error']==0
        return dict(won=item['won'],open=item['release'],revise=item.get('revise'),steps=len(item['track']))
    def common(a,b):
        assert a['start']==b['start']
        n=min(i for i in [a['release'],b['release'],a.get('revise'),b.get('revise'),len(a['track'])+1,len(b['track'])+1] if i is not None)-1
        if n==0:
            return dict(common_steps=0,peak_joint_degrees=0.,peak_object_mm=0.,peak_xy_mm=0.,equal=True)
        qa,qb=[np.array(z['commands'][:n])for z in [a,b]]
        xa,xb=[np.array(z['track'][:n])for z in [a,b]]
        return dict(common_steps=n,peak_joint_degrees=float(np.rad2deg(np.max(abs(qa-qb)))),
                    peak_object_mm=float(np.linalg.norm(xa[:,:3]-xb[:,:3],axis=1).max()*1000.),
                    peak_xy_mm=float(np.abs(xa[:,:2]-xb[:,:2]).max()*1000.),
                    equal=bool(np.array_equal(qa,qb)and np.array_equal(xa,xb)))
    def pair(a,b):
        check=common(a,b)
        return dict(start=a['start'],clock=stats(a),arrival=stats(b),prefix=check)
    result={'stored':{s:pair(fixed[s],first[s])for s in first},
            'fresh':{s:pair(online_clock[s],online[s])for s in online},
            'solver':{s:common(fixed[s],online_clock[s])for s in first}}
    print('gates',[(name,k,sum(bool(r[k]['won']) for r in rows.values()),len(rows),sum(x['prefix']['equal']for x in rows.values()))for name,rows in list(result.items())[:2] for k in ('clock','arrival')])
    print('fresh',[(s,v['clock']['won'],v['arrival']['won'],v['arrival']['steps'],v['arrival']['revise'])for s,v in result['fresh'].items()])
    print('stored',[(s,v['clock']['won'],v['arrival']['won'])for s,v in result['stored'].items()])
    print('1176',result['solver']['1176'])
    extra=read('stuck')
    assert all(r['revise']==16 and r['track'][:15]==online['1176']['track'][:15] for r in extra.values())
    result['lateral1176']={s:stats(v) for s,v in extra.items()}
    flags=[]
    for k,v in online.items():
        if len(v['track'])<16:continue
        dist=np.asarray(v['track'])[:,0]-np.asarray(v['track'])[:,3]
        hit=any(t==15 and (n=='left_camera' or n.startswith('fl_link'))for t,_,n in v['hits'])
        if hit and v['contact'][14]==3 and dist[14]<-.10 and abs(dist[14]-dist[9])<.015:flags.append(k)
    result['flagged']=flags
    print('lateral',flags,result['lateral1176'])
    return result

if __name__=='__main__':
    data=main(Path(sys.argv[1]))
    Path(__file__).with_name('release106.json').write_text(json.dumps(data,indent=2),encoding='utf8')
