"""Apply source/geometry-backed fixes after identifying two systematic review defects."""
import copy,hashlib,json,sys,time
from pathlib import Path
import numpy as np
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56');D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
sys.path[:0]=[str(B/'data'),str(B/'inference')]
from robotwin50_pipeline import episode_data
from robotwin50_language import validate_labels
from build_visual_pair import prepare_source,decode_image,HEAD,calibration_at
from robotwin50_native import project_path

def main():
    stamp=time.time_ns();backup=D/f'contact-adjudication-{stamp}';backup.mkdir()
    manifest=json.loads((D/'source_manifest.json').read_text());rows=[]
    for task in ['lift_pot','dump_bin_bigbin']:
        cfg=next(s for s in manifest['sources'] if s['name']==task);source=prepare_source(cfg)
        for p in sorted((D/'annotations'/task).glob('episode_*.json')):
            a=json.loads(p.read_text());old=copy.deepcopy(a);ep=a['episode_index'];extra={}
            if task=='lift_pot':
                lifts=[s for s in a['segments'] if 'lift' in s['semantic_phase'] and 'grasp' not in s['semantic_phase'] and s['start_frame']>0]
                if not lifts:
                    rows.append(dict(task=task,episode=ep,changed=False,needs_visual_review=True,
                        reason='No separately labeled pre-lift contact boundary; ask the existing visual annotator to locate both handles.'))
                    continue
                contact_frame=lifts[0]['start_frame']-1
                _,table,_,_,native,prompts=episode_data(cfg,source,ep)
                raw=decode_image(table[HEAD][0].as_py(),source['root']);h,w=raw.shape[:2]
                at=int(native['indices'][contact_frame]);ref=int(native['indices'][0])
                intr=calibration_at(native['intrinsic'],ref,(3,3));extr=calibration_at(native['extrinsic'],ref,(3,4))
                points=[]
                for arm in ['left','right']:
                    uv=project_path(native['arms'][arm]['tcp'][[at],:3],intr,extr,raw.shape)[0]
                    assert uv is not None and 0<=uv[0]<w and 0<=uv[1]<h,(task,ep,arm,uv)
                    points.append(dict(arm=arm,reference_frame=0,uv_normalized=[round(uv[0]/w,6),round(uv[1]/h,6)],
                        description=f'{arm.capitalize()} pot-handle contact target; held-object reference during the lift.',
                        point_role='contact_target',coordinate_source='recorded_tcp_at_pre_lift_contact',
                        source_canonical_frame=contact_frame))
                for s in a['segments']:
                    if s['arms']:s['operation_points']=[copy.deepcopy(v) for v in points if v['arm'] in s['arms']]
                reason='Both handles are contact targets despite no closing transition at engagement. Project pre-lift TCP contact endpoints into the initial fixed head view; keep the same reference while lifting. Do not relabel the preparatory free-space close as a grasp.'
                extra=dict(contact_frame=contact_frame,points=points)
            else:
                changed=0
                for s in a['segments']:
                    if not any(k in s['semantic_phase'] for k in ['pour','tilt_and_shake']):continue
                    assert 'left' in s['arms']
                    grasps=[e for q in a['segments'] for e in q.get('verified_events',[]) if e['arm']=='left' and e['kind']=='grasp' and e['native_frame']<=s['end_frame']]
                    assert grasps,(task,ep)
                    grasp=max(grasps,key=lambda e:e['native_frame'])
                    s['operation_points']=[]
                    if not any(e['arm']=='left' and e['kind']=='grasp' for e in s['verified_events']):s['verified_events'].append(copy.deepcopy(grasp))
                    changed+=1
                if not changed:
                    rows.append(dict(task=task,episode=ep,changed=False,needs_visual_review=True,
                        reason='No separately named pouring interval; inspect the continuous operation before changing its points.'))
                    continue
                reason='Pouring retains the verified left-hand grasp as an object reference. The old small-bin rim pixel was neither tracked nor a receiving-bin target. Opening orientation and receiving location remain in the fine instruction; no fictitious release or in-frame receiver is added.'
            validate_labels(a,task,ep,a['segments'][-1]['end_frame']+1)
            (backup/f'{task}-{ep:06d}.json').write_text(json.dumps(old,ensure_ascii=False,indent=2))
            a['provenance']['contact_semantics_adjudication']=dict(time=time.time(),adjudicator='controlling Codex session',reason=reason,**extra)
            a['observation_notes']=a.get('observation_notes','')+'\nControlling review: '+reason
            p.write_text(json.dumps(a,ensure_ascii=False,indent=2))
            rows.append(dict(task=task,episode=ep,changed=old['segments']!=a['segments'],reason=reason,**extra))
    result=dict(time=time.time(),backup=str(backup),rows=rows)
    (B/'results/contact-semantics-corrections-1204.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    pending=[dict(task=r['task'],episode=r['episode']) for r in rows if r.get('needs_visual_review')]
    pending += [dict(task='put_bottles_dustbin',episode=30),dict(task='place_empty_cup',episode=4)]
    for row in pending:row['recheck_after']=stamp/1e9
    (D/'quality-review-extra-1204.json').write_text(json.dumps(pending,indent=2))
    print(json.dumps(dict(count=len(rows),corrected=sum(not r.get('needs_visual_review') for r in rows),
        changed_this_pass=sum(r['changed'] for r in rows),pending=pending,backup=str(backup))))

if __name__=='__main__':main()
