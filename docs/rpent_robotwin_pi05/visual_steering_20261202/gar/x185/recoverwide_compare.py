"""Recompute paired, stationary-success comparisons from the public CPU traces."""
from collections import Counter
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parent
def read(name):return json.loads((ROOT/('recoverwide_'+name+'.json')).read_bytes())['items']
def passed(row,key):return bool(row[key] and row[key]['ok']and row[key]['stable'])
def compare(rows,before,after):
    good=lambda r:passed(r,after)
    base=lambda r:passed(r,before)
    return dict(n=len(rows),start=sum(map(base,rows)),end=sum(map(good,rows)),
      rescued=[r['seed']for r in rows if not base(r)and good(r)],lost=[r['seed']for r in rows if base(r)and not good(r)])
def feedback():
    scan=read('axis');assert len({r['seed']for r in scan})==len(scan)==48
    for name in ('wait8','wait160'):
        used=[r for r in scan if r[name]['edit']]
        assert all(r[name]['cut']>=r[name]['first']+int(name[4:])and r[name]['error']==0 for r in used)
        print('scan',name,'used',len(used),compare(scan,'base',name))
    cross=read('axis_near');assert len({(r['source'],r['seed'])for r in cross})==len(cross)==96
    for agent in ('x','pi'):
        batch=[r for r in cross if r['source']==agent];assert len(batch)==48
        if agent=='x':
            assert all((x['seed'],x['base'],x['wait160'])==(y['seed'],y['base'],y['wait160'])for x,y in zip(batch,scan))
        for name in ('near','wait160'):
            used=[r[name]for r in batch if r[name]['edit']]
            assert all(q['error']==0 and (q['gap_mm']<=120 or q['cut']>=q['first']+160)for q in used)
            print('scan',agent,name,'used',len(used),compare(batch,'base',name))
    hand=read('handoff');assert len({(r['source'],r['seed'])for r in hand})==len(hand)==96
    for agent in ('x','pi'):
        selected=[r for r in hand if r['source']==agent];assert len(selected)==48
        used=[r for r in selected if 'cut'in r]
        print('handover',agent,Counter(r['reason']for r in used))
        for field in ('unchanged','retarget'):
            print('handover',agent,field,compare(selected,'base',field))
def controls():
    ctr=read('control'); others=read('transfer')
    assert len(ctr)==len(others)==124
    for r,q in zip(ctr,others):
        assert all(r[k]==q[k]for k in ('t','seed','cut','n','control','encoded'))
        assert all(q[k].get('prefix_error',0.)<1e-5 for k in ('registered','registered_binary','precise','precise_binary'))
        r.update(q)
    fields=('registered','gripper_only','ik_only','binary','registered_binary','precise','precise_binary')
    print('task','n',*fields,'with_hold')
    for t in [0,1,2,3,4,None]:
        subset=[r for r in ctr if t is None or r['t']==t]
        print(t,len(subset),*[sum(passed(r,k)for r in subset)for k in fields],
            sum(passed(r,'binary')or passed(r,'held')for r in subset))
    for name in ('q_vs_cmd_rad','q_vs_cmd_grip','q_vs_ik_rad','position_mm','max_ee_mm'):
        print(name,'max',max(q[name]for q in ctr))
    print('binary/precise',Counter((passed(r,'binary'),passed(r,'precise_binary'))for r in ctr))
def labels():
    registered,issued,offsets=map(read,('control','issued','timing'))
    swap=read('terminal')if (ROOT/'recoverwide_terminal.json').is_file()else None
    n=len(registered)
    assert len(issued)==len(offsets)==n==124
    assert sum(r['n']-r['cut']for r in registered)==22226
    keys=('key','t','seed','n','cut','control','source')
    marks=[]
    for i,(q,a,o)in enumerate(zip(registered,issued,offsets)):
        assert all(q[k]==a[k]==o[k]for k in keys)
        assert q['encoded']==o['registered']==a['plain'] and a['encoded']==o['issued']
        assert a['observed']==o['state']
        assert a['mixed_steps']==(a['cut']if a['source']in ('original','recaptured')else 0)
        for side in ('left','right'):
            assert a[side]['rows']==a['n']-a['cut'] and a[side]['grip_flip']==0
            assert a[side]['pose_error_mm']<.001
        assert a['gripper_only']['control']==q['gripper_only']['control']
        for field in ('binary','gripper_only','ik_only','fine','fine_binary'):
            assert a[field]['prefix_error']<1e-5
        f=dict(key=a['key'],t=a['t'],seed=a['seed'],source=a['source'],
            q=q['binary'],act=a['binary'],grip=a['gripper_only'],act_ik=a['ik_only'],
            act_fine_binary=a['fine_binary'],act_fine=a['fine'])
        if swap:
            y=swap[i]
            assert all(q[k]==y[k] for k in keys)
            for field,old,name in (('registered',q,'last_act'),('issued',a,'last_q')):
                assert y[field]['original']==old['binary']['control']
                f[name]=y[field]['mixed']
                assert f[name]['prefix_error']<1e-5
        marks.append(f)
    fields=list(marks[0])[4:]
    print('source','n',*fields,'paired won/lost')
    for group in ('all',0,1,2,3,4,'original','recaptured','alternate_ik','controller_only'):
        block=[r for r in marks if group in ('all',r['source'],r['t'])]
        c=compare(block,'q','act')
        print(group,len(block),*[sum(passed(r,k)for r in block)for k in fields],len(c['rescued']),len(c['lost']))
    for key in fields:
        print(key,'immediate',sum(r[key]['ok']for r in marks),
            'added',[r['key']for r in marks if not passed(r,'q')and passed(r,key)],
            'lost',[r['key']for r in marks if passed(r,'q')and not passed(r,key)])
    if swap:
        print('q / last_act / act / last_q',Counter(
            tuple(int(passed(r,k))for k in ('q','last_act','act','last_q'))for r in marks))
    if (ROOT/'recoverwide_origin.json').is_file():
        raw=read('origin');assert len(raw)==n
        for x,y,z in zip(raw,registered,issued):
            assert all(x[k]==y[k]==z[k]for k in keys)
            assert (x['issued_hold']is None)==z['binary']['ok']
            for field in ('registered','last_issued','last_registered','issued_hold'):
                if x[field]:assert x[field]['prefix_error']<1e-5
        for t in (0,1,2,3,4,None):
            seq=[x for x in raw if t in (None,x['t'])]
            print(t,'raw labels',len(seq),*[sum(passed(x,k)for x in seq)
                  for k in ('registered','last_issued','last_registered')],'issued +hold',
                  sum(passed(x,'issued_hold')or passed(y,'binary')for x,y in zip(raw,issued)if t in (None,x['t'])))
    print('finger flip',sum(r[arm]['grip_flip']for r in issued for arm in ('left','right')))
    print('max separate FK vs decoded, mm',max(r[arm]['pose_error_mm']for r in issued for arm in ('left','right')))
def quality():
    issued,retained,edges=read('issued'),read('quality'),json.loads((ROOT/'recoverwide_edges.json').read_bytes())
    new=edges['new']['items'];old=edges['old']['items']
    assert len(new)==len(issued)==len(retained)==124 and len(old)==86
    assert sum(v['n']-v['cut']for v in new)==22226
    assert sum(v['n']-v['cut']for v in old)==18001
    unstable=[]
    for a,b,e in zip(issued,retained,new):
        assert a['key']==b['key']==e['key'] and a['control']==b['control']
        assert a['encoded']==b['action_hash'] and b['physical']['n']==b['n']
        assert passed(b,'physical')and b['physical']['error']<1e-5
        assert b['joint_limit_excursion']==e['outside_rad']['max']==0
        assert 0<=b['grip_min']<=b['grip_max']<=1
        if passed(a,'binary'):
            assert 'binary' not in b
            continue
        assert all(a['binary'][k]==b['binary'][k]for k in ('n','ok','stable','control'))
        unstable.append((a,b))
    assert len(unstable)==23
    print('independent replays',len(retained),'max drift',max(r['physical']['error']for r in retained))
    print('failures by stage',Counter((b['t'],b['binary']['scene']['stage']) for a,b in unstable))
    print('gripper only, IK only',Counter((passed(a,'gripper_only'),passed(a,'ik_only'))for a,b in unstable))
    print('of 23 failures, round to float32 / continuous opening / precise IK',
          sum(passed(b,'round')for a,b in unstable),sum(passed(b,'continuous')for a,b in unstable),
          sum(passed(a,'fine_binary')for a,b in unstable))
    if (ROOT/'recoverwide_clipped.json').exists():
        clipped=read('clipped');assert len(clipped)==124
        for a,b in zip(issued,clipped):
            assert a['control']==b['control'] and a['key']==b['key'] and a['encoded']==b['action_hash']
            assert b['clipped']['prefix_error']<1e-5 and b['open32']['prefix_error']<1e-5
        print('clip',sum(z['outside']for z in clipped),'gt .01',sum(z['gt01']for z in clipped))
        for key in ('clipped','open32'):
            print(key,sum(passed(v,key)for v in clipped),
                  [v['key']for v in clipped if not passed(v,key)])
    if (ROOT/'recoverwide_outliers.json').exists():
        for b in read('outliers'):
            rec,=[a for a in issued if a['key']==b['key']]
            assert rec['control']==b['control'] and passed(b,'replay')
            print('edge',b['key'],b['events']['translation_mm'],b['ik_joint_diff_rad'])
if __name__=='__main__':
    feedback();controls()
    if (ROOT/'recoverwide_issued.json').is_file():labels()
    if (ROOT/'recoverwide_quality.json').is_file():quality()
