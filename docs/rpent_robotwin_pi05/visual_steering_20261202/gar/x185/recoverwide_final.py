"""Merge public capture/label audit receipts by exact key and hashes. No server access needed."""
import csv,json
from collections import Counter
from pathlib import Path
base=Path(__file__).resolve().parent
def items(s):
    return json.loads((base/('recoverwide'+('_'+s if s else '')+'.json')).read_bytes())['items']
def unique(key):
    rows=items(key);m={r['key']:r for r in rows};assert len(m)==len(rows)
    return m
def ok(z):return int(z['ok']and z['stable'])
def build():
    original='xrecover186-0-53';sub=original+'-smooth'
    extra,=items('smoothcheck')
    before=unique('verified')
    after=unique('smoothverified')
    assert set(after)=={sub} and len(before)==124 and original in before
    receipts={**before,**after}
    wrist=unique('wrist')
    assert len(wrist)==211 and set(receipts)<=set(wrist)
    for k in ('control','action_hash','registered_hash','state_hash','sha256'):
        assert before[original][k]!=after[sub][k]
    pred={name:unique(name) for name in ('quality','issued','control','impulse','clipped')}
    for name,data in pred.items():
        assert extra[name]['key']==sub
        data[sub]=extra[name]
    roles={(z['t'],z['seed']):z for z in items('prefix')}
    change,=items('smoothprefix')
    assert change['role']=='pre_grasp' and roles[0,53]['role']=='after_signal'
    roles[0,53]=change
    new=items('')
    assert len(new)==len(roles)==len(before)==124
    seen=set();result=[]
    for i,prior in enumerate(new):
        k=prior['key'];key=sub if k==original else k
        r=receipts[key];t,s=r['t'],r['seed']
        assert (t,s)==(prior['t'],prior['seed'])and (t,s)not in seen
        seen.add((t,s))
        q,a,c,h,b=(pred[f][key]for f in ('quality','issued','control','impulse','clipped'))
        role=roles[t,s];n=r['n'];cut=r['cut']
        assert all(v['control']==r['control']and v['cut']==cut for v in (role,q,a,c,h,b))
        assert q['action_hash']==r['action_hash']==a['encoded']==b['action_hash']
        assert r['target']=='issued'and r['state_hash']==a['observed']and r['registered_hash']==c['encoded']
        assert ok(q['physical'])and ok(h['replay'])and h['max_endpoint_error']==0
        assert r['drift']==q['physical']['error']==h['replay']['error']==0
        assert r['checked_windows']==n-cut==r['checked_rgb']
        assert q['joint_limit_excursion']==0 and role['source']==r['prefix_type']
        w=wrist[key]
        assert w['control']==r['control']and w['steps']==h['steps']and w['cut']==cut
        assert ok(w['replay'])and w['replay']['error']==0
        result.append(dict(i=i,t=t,seed=s,key=key,failure=r['failure'],prefix=r['prefix_type'],branch=r['branch'],
             cut=cut,n=n,starts=n-cut,first_closure=role['first_closure'],role=role['role'],teacher=int(r['teacher']),
             replay_max=r['drift'],physics_steps=h['steps'],peak_mm_4ms=round(h['peak_mm'],3),
             wrist_peak_mm=round(w['peak_mm'],3),wrist_peak_step=w['at'],
             solve_registered=ok(c['binary']),solve_issued=ok(a['binary']),clip=ok(b['clipped']),
             action_sha256=r['action_hash'],state_sha256=r['state_hash'],control_sha256=r['control'],rgb_sha256=r['sha256']))
    assert len({(x['t'],x['failure'])for x in result})==17
    assert len({x['control_sha256']for x in result})==124
    assert sum(x['starts']for x in result)==22402 and sum(x['n']for x in result)==29783
    assert sum(x['teacher']for x in result)==96
    assert sum(x['solve_registered']for x in result)==89 and sum(x['solve_issued']for x in result)==102
    print('roles',Counter(x['role']for x in result))
    print('time offsets',[sum(max(0,x['starts']-j)for x in result)for j in (0,40,80,120,160)])
    for t in range(5):
        samples=[x for x in result if x['t']==t]
        print(t,len(samples),[sum(x[k]for x in samples)for k in
             ('teacher','n','starts','physics_steps','solve_registered','solve_issued','clip')])
    with (base/'recoverwide_final.csv').open('w',newline='',encoding='utf8')as out:
        csvout=csv.DictWriter(out,fieldnames=list(result[0]),lineterminator='\n')
        csvout.writeheader();csvout.writerows(result)
if __name__=='__main__':build()
