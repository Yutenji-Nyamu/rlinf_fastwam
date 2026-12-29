"""Summarize failures and project recovery receipts only, excluding paths and operational metadata."""
import csv, json, sys
from collections import Counter, defaultdict
from pathlib import Path

def read(path):
    return json.loads(path.read_bytes())
def build(base):
    result={}
    for key in ('native','trial','push','retarget','direct','restage','retry','followup','scan'):
        result[key]={path.stem:read(path) for path in sorted((base/key).glob('*.json'))}
    result['todo']=read(base/'todo.json')
    assert len(set((t,s)for t,s,_ in result['todo']))==124
    return result

def join(doc):
    root=Path(__file__).resolve().parent
    audit=read(root/'failuremap186.json')
    panel={(int(x['t']),int(x['seed'])):x for x in
           csv.DictReader((root/'recoverypanel186.csv').read_text(encoding='utf-8-sig').splitlines())}
    rows=[]
    order={(t,s):i for i,(t,s,n) in enumerate(doc['todo'])}
    for r in audit['rows']:
        if r['x']:continue
        t,s=r['t'],r['seed']
        p=panel[t,s]
        key=f'{t}-{s}'
        a=doc['native'].get(key,{})
        trial=doc['trial'].get(key,{})
        fast=doc['direct'].get(key,{})
        if fast:
            assert (fast['status']=='controller_only')==bool(int(p['replay_x']))
        if trial.get('status')=='verified_hybrid':
            end=trial['trials'][-1]
            assert end['ok'] and end['stable'] and end['valid']==end['cut']
            assert end['prefix_abs']<1e-5 and end['replay_abs']==0 and end['replay_ok']
            assert end['cut']>0 and end['n']>end['cut']
            assert trial['x_sha']==fast.get('source',trial['x_sha'])
        if fast.get('status')=='verified_direct':
            e=fast['trials'][-1]
            assert e['ok'] and e['stable'] and e['error']==e['q_err']==e['replay_abs']==0
            assert e['replay_ok'] and not fast['control']['ok']
        row=dict(task=t,seed=s,stage=r['stage'],outside185=p['outside185'],
                 pi=int(r['native']),pi180=int(r['react180']),prior185=int('repair185'in r),
                 observed=p['flags'],peak_mm='/'.join(map(str,r['peak_mm'])),order=order[t,s],
                 native_captured=a.get('n',''),native_first_drift=a.get('first_bad',''),
                 native_valid=trial.get('control',{}).get('valid',''),native_status=trial.get('status','uncaptured' if not a else 'pending'),
                 direct_control=int(p['replay_x']),direct_status=fast.get('status','pending'))
        for name,data in [('native',trial),('direct',fast)]:
            checked=data.get('status') in ('verified_hybrid','verified_direct')
            e=data['trials'][-1] if checked else {}
            cut=e.get('cut')
            method=e.get('method','')
            if checked and name=='native' and cut not in r['checkpoints'] and method=='observed':
                method='early_no_flag'
            if checked and name=='native' and method.startswith('preclose'):
                step=r['close'][r.get('side',0)]
                if step and step-cut!=int(method[8:]):method='earlier_prefix_limit'
            row[name+'_cut']=cut
            row[name+'_kind']=method
            row[name+'_steps']=e.get('n','')
            row[name+'_tries']=len(data.get('trials',[]))
        second=doc.get('restage',{}).get(key,{}).get('trials',[])
        last=second[-1] if second else {}
        if last.get('verified'):
            assert last['ok'] and last['stable'] and last['captured_abs']<1e-5
            row['recapture_status']='original_match' if last['original_abs']<1e-5 else 'recapture_only'
        else:
            row['recapture_status']='no_verified_branch' if second else ''
        row['recapture_tries']=len(second)
        for name in ('method','cut','n','original_abs','object_mm','tcp_mm'):
            row['recapture_'+name]=last.get(name,'') if last.get('verified') else ''
        retry=doc.get('retry',{}).get(key,{}).get('trials',[])
        row['direct_retry_n']=len(retry)
        row['direct_retry_ok']=int(bool(retry[-1].get('verified'))) if retry else ''
        if retry:
            assert fast['status']=='no_verified_branch' and retry[-1]['error']==0
            if row['direct_retry_ok']:assert retry[-1]['ok'] and retry[-1]['stable']
        scan=doc.get('scan',{}).get(key,{}).get('trials',[])
        row['direct_scan_n']=len(scan)
        row['direct_scan_ok']=int(bool(scan[-1].get('verified'))) if scan else ''
        if scan:assert retry and not row['direct_retry_ok'] and scan[-1]['error']==0
        row['direct_final']=('verified_direct' if row['direct_retry_ok'] or row['direct_scan_ok'] else row['direct_status'])
        controls=[a for v in doc.get('followup',{}).values() if v['t']==t and v['seed']==s for a in v['trials']]
        row['extra_control_n']=len(controls)
        row['extra_control_ok']=sum(bool(a.get('verified')) for a in controls)
        if (t,s)==(1,24):
            for group in ('push','retarget'):
                variants=[x for v in doc[group].values()for x in v]
                keep=[x for x in variants if x.get('verified')]
                assert all(x['ok'] and x['stable'] and x['cut']==43 for x in keep)
                assert len({x['prefix'] for x in keep})<=1
                row[group+'_at43']=str(len(keep))+'/'+str(len(variants))
        else:
            row['push_at43']=row['retarget_at43']=''
        rows.append(row)
    assert len(rows)==len(order)==124
    with (root/'xremedy186.csv').open('w',newline='',encoding='utf-8')as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for t in (*range(5),None):
        sub=[r for r in rows if t is None or r['task']==t]
        print(t,len(sub),[(k,dict(Counter(r[k]for r in sub)))for k in ('native_status','direct_status')],
              'trials',sum(r['native_tries']for r in sub),sum(r['direct_tries']for r in sub))

if __name__=='__main__':
    if len(sys.argv)>1:print(json.dumps(build(Path(sys.argv[1])),separators=(',',':')))
    else:join(read(Path(__file__).with_name('xremedy186.json')))
