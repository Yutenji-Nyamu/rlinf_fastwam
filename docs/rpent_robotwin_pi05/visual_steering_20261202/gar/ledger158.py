"""Small public inventory. Each row points to an immutable control tape, not an image claim."""
from plan158 import B,M,D,G,read,write,digest
import sys,collections,hashlib,os,numpy as np
def run():
    book=read(B/'public/cabinet-train-origin192-v1.json')['by_seed']
    rows=read(D/'manifest.json')
    assert len(rows)==378
    out=[]; paraphrase=0
    match=read(M/'match152.json')
    train_id={r['seed']:r['episode']for r in rows if r['style']=='fast'}
    assert len(set(train_id.values()))==len(train_id)==34
    for r in rows:
        if r['style']=='recovery':continue
        t=r['starts']
        assert t==list(range(r.get('cut',0),r['stop']))
        scene_text=book[str(r['seed'])]['text']
        expected=scene_text if r.get('stage')=='retreat'else match[str(train_id[r['seed']])]['text']
        assert r['text']==expected,r['key']
        paraphrase+=int(scene_text!=expected)
        f=D/'state'/(r['key']+'.npy')
        q=np.load(f)
        assert q.shape==(r['n']+1,14) and np.isfinite(q).all()
        item=dict(episode=r['key'],seed=r['seed'],pool=r['style'],actions=r['n'],first=t[0],last=t[-1],starts=len(t),
                  control=r['control'],state=digest(f))
        if r['style']=='follow':
            item.update(stage=r['stage'],group=r['group'],ratio=r['branch'],key_step=r['goals'][0],focus=r['focus'],
                        angle_deg=np.rad2deg(q[r['goals'][0],r['col']:r['col']+6].astype('d')).round(3).tolist())
        else:item['events']={k:r['events'][k][0] for k in ('close','grab','release')}
        out.append(item)
    assert len(out)==370 and sum(x['starts']for x in out)==94283
    write(M/'ledger158.json',dict(episodes=out,controls_only=True,physical=98648,alternate_language=paraphrase,
                manifest=digest(D/'manifest.json'),plan=digest(D/'plan.json')))
    print([r for r in out if '281-carry'in r['episode']],flush=True)
if __name__=='__main__':run()
