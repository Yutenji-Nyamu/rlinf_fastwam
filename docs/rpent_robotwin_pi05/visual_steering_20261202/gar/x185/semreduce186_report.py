"""Read-only merge. Keep original results when no smaller plan settles successfully."""
import csv,json,sys
from collections import Counter
from statistics import median
import semextra186_index as old
from semantic186 import H,read,panel


def one(t,item,case,partial):
    a=old.index_scene(t,item,case)
    s=a['seed']
    stem=f'{t}-{s}.json'
    out=dict(t=t,task=a['task'],seed=s,source=a['source'],initial_stage=a['stage'],
             initial_recipe=a['recipe'],initial_goals=a['goals'],initial_feedback=a['state_feedback'],
             initial_edits=a['edits'],reset_geometry=a['reset_geometry'],
             checked=0,attempts=0,settled=0,accepted=0,reduced=0,method='original',
             removed='',xyz=a['xyz'],rot6d=a['rot6d'],opening=a['opening'],
             goals=a['goals'],saving=0,checks_state=a['checks_state'],state_feedback=a['state_feedback'],
             feedback_xyz=a['feedback_xyz'],edits=a['edits'],ok=a['ok'],stable=a['stable'],
             steps=a['steps'],source_receipt=a['source_receipt'],original_receipt=a['receipt'],
             receipt=a['receipt'],receipt_key=a['receipt_key'],source_sha256=a['source_sha256'],
             command_sha256=a['command_sha256'],layout_sha256=a['layout_sha256'])
    sparse=a['stage']=='sparse'
    file=('semreduce186/trial/' if sparse else 'semreduce186/feedback/trial/')+stem
    candidates=[]
    def compare(method,path,key,rec,removed,xyz,rot,opening,goals,eds=None):
        assert rec['ok'] and rec['stable']
        if goals>=a['goals']:return
        eds=eds or []
        options=dict(method=method,receipt=path,receipt_key=key,steps=rec['n'],command_sha256=rec['sha'],
                     removed=removed,xyz=xyz,rot6d=rot,opening=opening,goals=goals,saving=a['goals']-goals,
                     state_feedback=int(bool(eds)),feedback_xyz=len(eds),
                     edits='|'.join(f"{d['name']}@{d['at']}"for d in eds))
        candidates.append(options)
    if (H/file).is_file():
        z=read(H/file)
        assert (z['t'],z['seed'])==(t,s)
        out.update(checked=1,attempts=len(z['trials']),settled=sum(int(r['stable'])for r in z['trials']))
        for j,r in enumerate(z['trials']):
            key=f'trials[{j}]'
            meta=z if sparse else r
            assert meta['source_hash']==a['source_sha256']
            if sparse:
                assert z['budget']==a['goals'] and z['recipe']==a['recipe']
                if not r['stable']:continue
                k=r['cut']
                removed='|'.join(f'{h}.pose.{u}.{name}'for h,u,name,_ in z['order'][:k])
                compare('least_deviation',file,key,r,removed,a['xyz']-k,a['rot6d']-k,a['opening'],a['goals']-k)
            else:
                assert r['before']==a['goals']
                if not r['accepted']:continue
                parts=Counter(d['kind']for d in r['targets'])
                removed='|'.join(f'{h}.pose.{u}.{name}'for h,u,name,_ in r['order'])
                compare('adjusted_replay',file,key,r,removed,parts['xyz']+len(r['edits']),
                        parts['rot6d'],parts['opening'],r['after'],r['edits'])
        out['accepted']=len(candidates)
    elif not partial:raise FileNotFoundError(file)
    if (H/'semprune186/full'/stem).is_file():
        for label in ('drop_waypoint','trim','trim_more'):
            root='semprune186' if label=='drop_waypoint' else 'semprune_pair186'
            loc=f'{root}/{label}/{stem}'
            r=read(H/loc)
            assert sparse and r['recipe']==a['recipe'] and r['source_hash']==a['source_sha256']
            if not r['stable']:continue
            fields=Counter(j for h,j,k,event in r['removed'])
            pose=Counter((h,k)for h,j,k,event in r['removed']if j<2)
            cut=sum(v==2 for v in pose.values())
            assert fields[2]==0
            removed='|'.join(f'{h}.{j}.{k}.{event}'for h,j,k,event in r['removed'])
            compare(label,loc,'root',r,removed,a['xyz']-fields[0],a['rot6d']-fields[1],a['opening'],a['goals']-cut)
    if candidates:
        pick=min(candidates,key=lambda d:(d['goals'],-d['rot6d'],d['steps']))
        out.update(reduced=1,**pick)
    assert out['stable'] and out['ok'] and out['goals']<=out['initial_goals']
    assert out['opening']==a['opening'] and out['xyz']+out['opening']==out['goals']
    return out


def trials(batch):
    for row in batch:
        if not row['checked']:continue
        t,s=row['t'],row['seed']
        sparse=row['initial_stage']=='sparse'
        path=('semreduce186/trial/'if sparse else 'semreduce186/feedback/trial/')+f'{t}-{s}.json'
        rec=read(H/path)
        for n,z in enumerate(rec['trials']):
            if sparse:
                goals=row['initial_goals']-z['cut']
                order=rec['order'][:z['cut']]
                accepted=z['stable']
            else:
                goals=z['after']
                order=z['order']
                accepted=z['accepted']
            check=z.get('recheck')
            hold=z.get('hold')
            yield dict(t=t,seed=s,stage=row['initial_stage'],trial=n,old=row['initial_goals'],new=goals,
                       deleted=len(order),added_xyz=len(z.get('edits',[])),
                       deleted_pose='|'.join(f'{a}.{u}.{name}.{mm:.3f}' for a,u,name,mm in order),
                       steps=z['n'],ok=int(z['ok']),stable=int(z['stable']),
                       before_feedback_steps=hold[0] if hold else '',
                       recheck_steps=check['n'] if check else '',
                       recheck_stable=int(check['ok'] and check['stable']) if check else '',
                       accepted=int(accepted),selected=int(row['command_sha256']==z['sha']),
                       receipt=path,command_sha256=z['sha'])


def examples(batch):
    # Show one verified set per task, using existing records only.
    result=[]
    for t in range(5):
        eligible=[d for d in batch if d['t']==t and d['method'] in ('adjusted_replay','least_deviation')]
        if not eligible:continue
        def preferred(d):
            return (d['seed'] in {0:[877],2:[77,134],3:[151]}.get(t,[]),d['state_feedback'],d['saving'])
        row=max(eligible,key=preferred)
        rec=read(H/row['receipt'])
        trial=next(a for a in rec['trials'] if a['sha']==row['command_sha256'])
        points=trial['targets'] if 'targets' in trial else rec['points']
        edits=trial.get('edits',[])
        assert Counter(d['kind'] for d in points)==dict(xyz=row['xyz']-len(edits),
                rot6d=row['rot6d'],opening=row['opening'])
        result.append(dict(t=t,seed=row['seed'],source=row['source'],command_sha256=trial['sha'],
                           recipe=row['initial_recipe'],speed=trial.get('speed',1),
                           goals=row['goals'],edits=edits,points=points))
    return result


def main():
    batch=[one(t,item,c,'--partial' in sys.argv)for t,item in enumerate(panel())for c in item['cases']]
    assert len(batch)==len(set((d['t'],d['seed'])for d in batch))==240
    if '--examples' in sys.argv:
        print(json.dumps(examples(batch),allow_nan=False,separators=(',',':')))
    elif '--csv' in sys.argv or '--trials' in sys.argv:
        if '--trials' in sys.argv:batch=list(trials(batch))
        out=csv.DictWriter(sys.stdout,fieldnames=batch[0],lineterminator='\n')
        out.writeheader()
        out.writerows(batch)
    else:
        for t in range(6):
            pool=[d for d in batch if t==5 or d['t']==t]
            print(t,{k:sum(d[k]for d in pool)for k in ('checked','attempts','settled','accepted','reduced',
                'initial_goals','goals','saving','state_feedback')},'median',median(d['goals']for d in pool))
        print('methods',Counter(d['method']for d in batch))
        print('stages',Counter((d['initial_stage'],d['method'])for d in batch))
        print('remaining',[(d['t'],d['seed'])for d in batch if d['checked'] and not d['reduced']])


if __name__=='__main__':main()
