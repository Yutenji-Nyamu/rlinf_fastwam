"""Read-only 240-row manifest. Reads stored CPU receipts, never reruns physics."""
import csv
import sys
from collections import Counter
from statistics import median
import semfinal186_report as first
from semfinal186_report import se,ok


def index_scene(t,item,case):
    s,episode,layout=case[:3]
    stem=f'{t}-{s}'
    task=item['task']
    def get(ref):
        rec=se.read(se.H/ref)
        assert (rec['t'],rec['seed'])==(t,s)
        return rec
    summary=first.row(t,s,item)
    base=f'semantic186/{stem}.json'
    alt=f'semrepair186/{stem}/result.json'
    origin=base
    plan_ref=check_ref=precondition=command=trigger=''
    checks_state=extra=0
    steps=''
    recipe=summary['recipe']
    stage='sparse'
    if recipe:
        if recipe in ('event','second_event'):
            if recipe=='second_event':
                origin=f"semrepair186/{stem}/{summary['from_source']}.json"
            path=origin
            key='trials.semantic'
            trial=get(path)['trials']['semantic']
            arm,jaw=trial['arm_times'],trial['opening']
            assert trial['fields']==2*arm+jaw
        elif recipe in ('contact','bend'):
            path=f'semthin186/{stem}.json'
            key='variants.'+recipe
            trial=get(path)['variants'][recipe]
            arm,jaw=trial['arm_times'],trial['jaw']
            assert trial['fields']==2*arm+jaw
        else:
            tag,label=recipe.split('_')
            assert tag in ('alternate','base')
            if tag=='alternate':origin=alt
            path=f'semfinal186/{tag}/{stem}.json'
            key='trials.'+label
            plan=get(path)
            assert plan['source_hash']==get(origin)['source_hash'] and plan['chosen']==label
            trial=plan['trials'][label]
            arm,jaw=trial['arm_times'],trial['jaw']
        assert arm+jaw==summary['guides'] and get(origin)['source']==summary['from_source']
    else:
        end=f'semfinal186/end/{stem}.json'
        z=get(end) if (se.H/end).is_file() else {}
        if ok(z.get('hold',{})) or ok(z.get('feedback',{})) or (t,s)==(4,537):
            if (t,s)==(4,537):
                path='semfinal186/scan/-2.json'
                z=get(path)
                assert z['adjustment_mm']==-2
                stage='scan_probe'
                recipe='lower_grasp_2mm_axis'
                key='feedback'
                tag='base'
            else:
                path=end
                tag=z['tag']
                if ok(z['hold']):
                    stage=key=recipe='hold'
                else:
                    stage=key='feedback'
                    recipe=z['feedback']['kind']
            trial=z[key]
            if tag=='alternate':origin=alt
            plan_ref=f'semfinal186/{tag}/{stem}.json'
            plan=get(plan_ref)
            assert plan['source_hash']==z['source_hash']==get(origin)['source_hash']
            anchor=plan['trials']['extra16']
            assert anchor['total']==z.get('initial',z.get('guides'))
            if 'prefix'in z:assert anchor['command_sha256']==z['prefix']
            arm,jaw=anchor['arm_times'],anchor['jaw']
            if key=='feedback':
                checks_state=1
                extra=sum(any(value!=0 for value in shift)for shift in trial['shift_m'])
                trigger=recipe+'@'+str(trial['start'])
        else:
            checks=list((se.H/'semextra186').glob('verify*/'+stem+'.json'))
            assert len(checks)==1
            check_ref=checks[0].relative_to(se.H).as_posix()
            recheck=get(check_ref)
            assert ok(recheck)
            result=recheck['results'][-1]
            recipe=result['name']
            path=f'semextra186/{recipe}/{stem}.json'
            stage='additional'
            key='root'
            trial=get(path)
            checks_state=int(trial['feedback'])
            command=trial['sha']
            assert ok(result) and result['command']==command
            assert result['planned']==trial['n']==result['n']==recheck['n']
            if (t,s)==(0,877):origin=alt
            assert get(origin)['source_hash']==trial['source_hash']
            fields=Counter(pt['kind']for pt in trial['targets'])
            arm,jaw=fields['xyz'],fields['opening']
            assert fields['rot6d']==arm and arm+jaw==trial['guides']
            extra=len(trial['edits'])
            assert result['goals']==arm+jaw+extra
            trigger='|'.join(e['name']+'@'+str(e['at']) for e in trial['edits'])
            if 'cube' in trial:precondition='cube_pose'
            if 'xy_mm' in trial:precondition='basket_target'
            if 'first_adjustments' in trial:precondition='object_center'
    src=get(origin)
    assert src['task']==task and src['scenes']==item['bank_sha256'] and ok(src['trials']['original'])
    assert trial['stable']
    if recipe in ('contact','bend'):
        # semthin stored only the conjunction ok AND stable, with no n or command digest.
        proof='joint'
    else:
        assert ok(trial)
        proof='separate'
        steps=trial['n']
        if not command:command=trial['command_sha256']
        assert len(command)==64
    return dict(t=t,task=task,seed=s,sentence_from_episode=episode,stage=stage,recipe=recipe,
                source=src['source'],source_steps=src['length'],reset_geometry=precondition,
                checks_state=checks_state,state_feedback=int(extra>0),edits=trigger,pose=arm,opening=jaw,
                feedback_xyz=extra,xyz=arm+extra,rot6d=arm,goals=arm+jaw+extra,
                ok=1,stable=1,proof=proof,steps=steps,source_receipt=origin,plan_receipt=plan_ref,
                receipt=path,receipt_key=key,recheck=check_ref,source_sha256=src['source_hash'],
                command_sha256=command,layout_sha256=layout,bank_sha256=item['bank_sha256'])


def main():
    assert __debug__
    rows=[index_scene(t,item,case) for t,item in enumerate(se.panel())for case in item['cases']]
    assert len(rows)==len({(z['t'],z['seed'])for z in rows})==240
    assert Counter(r['stage']for r in rows)==dict(sparse=213,hold=1,feedback=9,scan_probe=1,additional=16)
    if '--csv' in sys.argv:
        out=csv.DictWriter(sys.stdout,fieldnames=rows[0],lineterminator='\n')
        out.writeheader()
        out.writerows(rows)
    else:
        for t in range(6):
            scene=[r for r in rows if t==5 or r['t']==t]
            goals=[r['goals'] for r in scene]
            print(t,len(scene),'goals',min(goals),median(goals),max(goals),
                  'with feedback',sum(r['state_feedback']for r in scene),
                  'with reset geometry',sum(bool(r['reset_geometry']) for r in scene),
                  'joint only',sum(r['proof']=='joint' for r in scene))
        print(Counter(r['source'] for r in rows))
        print(Counter(r['recipe'] for r in rows))


if __name__=='__main__':main()
