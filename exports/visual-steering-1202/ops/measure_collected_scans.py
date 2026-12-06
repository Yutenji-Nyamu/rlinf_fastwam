"""Measure scanner/receiver staging across all already successful source seeds, without model calls."""
import collections
import concurrent.futures
import json
from pathlib import Path
import sys

import numpy as np

from random_collected_review import BASE, DATA, read, dump
sys.path[:0]=[str(BASE/'data'),str(BASE/'inference')]
from recorded_contact_review import measure_scan, scanned_policy_chunk_starts
from recovery_execution import recorded_execution_evidence, terminal_attempt


def scan_case(done):
    case=read(done);run=Path(case['policy_run'])
    steps=run/'native_steps/policy'
    records,_=terminal_attempt([json.loads(line) for line in (steps/'steps.jsonl').read_text().splitlines()])
    assert records[-1]['episode_status']['eval_success'] is True
    with np.load(steps/records[0]['arrays'],allow_pickle=False) as first:
        if 'scene_points_json' not in first:
            return dict(seed=case['seed'],status='visual_review',reason='actor stream not recorded')
    scenes=[];intrinsic=[];extrinsic=[];arms={a:{'gripper':[],'tcp':[]} for a in ('left','right')}
    for i,record in enumerate(records):
        with np.load(steps/record['arrays'],allow_pickle=False) as z:
            if 'scene_points_json' not in z:
                return dict(seed=case['seed'],status='visual_review',reason='actor stream interrupted')
            scenes.append(json.loads(z['scene_points_json'].tobytes()))
            k=z['head_intrinsic_cv'].copy()
            if i==0:
                h,w=z['head'].shape[:2]
            k[0]*=640/w;k[1]*=480/h
            intrinsic.append(k);extrinsic.append(z['head_extrinsic_cv'])
            for a in arms:
                arms[a]['gripper'].append(float(z[a+'_gripper']))
                arms[a]['tcp'].append(z[a+'_tcp_pose'])
                if i==len(records)-1:
                    arms[a]['gripper'].append(float(z['after_'+a+'_gripper']))
                    arms[a]['tcp'].append(z['after_'+a+'_tcp_pose'])
    events=[]
    for a,values in arms.items():
        values['tcp']=np.asarray(values['tcp'])
        closed=np.asarray(values['gripper'])<=.5
        events.extend(dict(arm=a,native_frame=int(i),kind='close' if closed[i] else 'open')
                      for i in np.flatnonzero(closed[1:]!=closed[:-1])+1)
    native=dict(indices=np.arange(len(records)),scene_points=scenes,intrinsic=np.asarray(intrinsic),
                extrinsic=np.asarray(extrinsic),arms=arms,events=events)
    commands=recorded_execution_evidence(run,records).get('recorded_policy_commands',[])
    chunks=scanned_policy_chunk_starts(run,len(records))
    return dict(seed=case['seed'],frames=len(records),**measure_scan(native,(480,640,3),commands,chunks))


def main():
    cases=[p for p in sorted((DATA/'natural-rollouts/scan_object').glob('*/done.json')) if read(p)['status']=='natural_success']
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        rows=list(pool.map(scan_case,cases))
    counts=dict(collections.Counter(r['status'] for r in rows))
    report=dict(task='scan_object',outcome='natural_success',episodes=len(rows),counts=counts,
                reasons=dict(collections.Counter(r['reason'] for r in rows if 'reason'in r)),episodes_detail=rows)
    dump(BASE/'results/scan-contact-production-1206.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='episodes_detail'}))

if __name__=='__main__':main()
