"""Aggregate exact physical receipts by scene. Print lightweight per-scene records to stdout."""
import csv,sys,json
from statistics import median
from collections import Counter
import semantic186 as se
from semfinal186 import OUT,alt


def ok(z):return int(z.get('ok',False) and z.get('stable',False))


def row(t,s,item):
    stem=f'{t}-{s}'
    def read(path):
        if not path.is_file():return {}
        a=se.read(path)
        assert a['seed']==s and a['t']==t
        return a
    a=read(se.OUT/(stem+'.json'))
    assert a['scenes']==item['bank_sha256'] and a['task']==item['task']
    trial=a['trials']
    native=trial.get('original',{})
    ev=trial.get('semantic',{})
    thin=read(se.H/'semthin186'/(stem+'.json')).get('variants',{})
    if thin:assert ok(ev)==thin['event']['stable']
    repair=alt.OUT/stem
    b=read(repair/'result.json')
    archive=[a]
    for k in b.get('attempts',[]):
        if k['status'] in ['unstable_source','interpolation_failed','qualified']:
            z=read(repair/(k['source']+'.json'))
            assert z['source_hash']==k['source_hash'] and z['scenes']==a['scenes']
            archive.append(z)
    out=dict(t=t,seed=s,source=a['source'],steps=a.get('length',0),
             initial=a.get('status','missing'),success=int(native.get('ok',False)),
             stable=ok(native),dense_ik=ok(trial.get('dense_ik',{})),
             event_success=int(ev.get('ok',False)),event=ok(ev),
             contact=int(thin.get('contact',{}).get('stable',False)),
             bend=int(thin.get('bend',{}).get('stable',False)),
             first_support=int(a.get('status')=='qualified'),
             retry=b.get('status',''),second=b.get('source',''),
             sources_checked=sum('original'in z['trials']for z in archive),
             verified_source=max(ok(z['trials'].get('original',{}))for z in archive))
    candidates=[]
    for k,v in thin.items():
        if v['stable']:candidates.append((v['arm_times']+v['jaw'],k,a['source']))
    out['first_sparse']=int(bool(candidates))
    for tag,src in [('base',a),('alternate',b)]:
        extra=read(OUT/tag/(stem+'.json'))
        out[tag]=''
        if extra:
            assert src['source_hash']==extra['source_hash']
            out[tag]=extra.get('chosen','failed')
            for key,u in extra['trials'].items():
                if ok(u):
                    candidates.append((u['total'],tag+'_'+key,src['source']))
        if tag=='base':out['same_source_sparse']=int(bool(candidates))
    for z in archive[1:]:
        u=z['trials'].get('semantic',{})
        if ok(u):candidates.append((u['arm_times']+u['opening'],'second_event',z['source']))
    out['sparse']=int(bool(candidates))
    out['guides'],out['recipe'],out['from_source']=min(candidates) if candidates else ('','','')
    out['incl_dense_support']=int(bool(candidates) or any(z.get('status')=='qualified' for z in archive))
    for key in ('xyz','rot6d','pose','opening'):
        out['drop_'+key]=ok(trial['drop_'+key]) if ok(ev) else ''
    end=read(OUT/'end'/(stem+'.json'))
    if end:
        support=read(OUT/end['tag']/(stem+'.json'))
        assert support['source_hash']==end['source_hash']
        assert support['trials']['extra16']['command_sha256']==end['prefix']
    fb=end.get('feedback',{})
    out['hold']=ok(end['hold']) if end else ''
    out.update(feedback=fb.get('kind',''),
               feedback_stable=ok(fb) if fb else '',
               end_gap_mm=round(end['gap_m']*1000,2) if 'gap_m' in end else '',
               with_hold=int(bool(out['sparse'] or out['hold'])),
               with_feedback=int(bool(out['sparse'] or out['hold'] or ok(fb))))
    out['scan_probe']=''
    if (t,s)==(4,537):
        checks=[read(p) for p in sorted((OUT/'scan').glob('*.json'))]
        passed=[q['adjustment_mm']for q in checks if ok(q.get('feedback',{})) or ok(q['direct'])]
        out['scan_probe']=passed[0] if passed else ''
    out['with_probe']=int(bool(out['with_feedback'] or out['scan_probe']))
    out['all_sources_all_methods']=max(out['with_probe'],out['incl_dense_support'])
    mid=se.read(se.H/'mid182/panel.json')[a['task']]
    for key in ('native','autonomous','reactive'):
        out['ref_'+key]=int(mid[key][str(s)]['success'])
    return out


def report():
    result=[]
    for t,item in enumerate(se.panel()):
        for s,*_ in item['cases']:
            result.append(row(t,s,item))
    return result


def summary(rows):
    counts=('success','stable','dense_ik','event_success','event','contact','bend','first_sparse',
            'first_support','same_source_sparse','sparse','incl_dense_support','verified_source',
            'with_hold','with_feedback','with_probe','all_sources_all_methods')
    for t in range(6):
        batch=[z for z in rows if t==5 or z['t']==t]
        nums=[z['guides']for z in batch if z['sparse']]
        print(t,dict((k,sum(z[k] for z in batch))for k in counts),'median',median(nums),
              'median_steps',median(z['steps']for z in batch if z['steps']),
              'base_done',sum(bool(z['base'])for z in batch),'alt_done',sum(bool(z['alternate'])for z in batch),
              'retry',Counter(z['retry']for z in batch if z['retry']))
        if t<5:print('sparse failed',[z['seed']for z in batch if not z['sparse']],
                     'all failed',[z['seed']for z in batch if not z['incl_dense_support']])


if __name__=='__main__':
    rows=report()
    if '--csv' in sys.argv:
        writer=csv.DictWriter(sys.stdout,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    else:summary(rows)
