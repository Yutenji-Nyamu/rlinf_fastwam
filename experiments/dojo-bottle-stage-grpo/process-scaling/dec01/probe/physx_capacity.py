"""Choose a single aggregate-pair buffer from observed high water and compare replays."""
import json
from pathlib import Path
import re


def choose_capacity(results):
    previous=set()
    high=[]
    for run in results:
        stats=run['readouts']['end']
        if run['width']!=16 or run['requested_capacity'] is not None or not run['chunks']:
            raise ValueError('Capacity selection requires the two unmodified 16-lane runs')
        if stats['nb_dynamic_rigids']<=0 or max(stats.get('gpu_mem_rigid_contact_count',0),stats.get('gpu_mem_heap',0))<=0:
            raise ValueError('The runtime did not return active GPU physics statistics')
        previous.add(stats['aggregate_capacity'])
        high.append(stats['gpu_mem_found_lost_aggregate_pairs'])
    if len(previous)!=1 or len(high)!=2 or min(high)<0:
        raise ValueError('Need comparable GPU5/6 baseline high-water counts')
    old=previous.pop()
    # Keep at least one million pairs for unobserved layouts, or four times the observed maximum.
    needed=max(2**20,4*max(high))
    candidate=1<<(needed-1).bit_length()
    if candidate>=old:
        raise ValueError(f'Observed high water leaves no room to shrink the original {old} entries')
    return candidate


def overflow_logs(worker):
    warnings=[]
    for name in ('sim.log','kit.log'):
        log=worker.parent/name
        if log.exists():
            for line in log.read_text(errors='replace').splitlines():
                if re.search(r'(?:PhysX|[Bb]road.?[Pp]hase|[Pp]air|[Cc]ontact).*(?:overflow|at least \d+|miss interactions|discarded)|needs to increase.*[Cc]apacity',line,re.I):
                    warnings.append(line[-320:])
    return warnings


def compare_runs(base_worker:Path, candidate_worker:Path):
    import numpy as np
    base_worker,candidate_worker=Path(base_worker),Path(candidate_worker)
    a,b=[json.loads((p/'physx-result.json').read_bytes()) for p in (base_worker,candidate_worker)]
    if a['layouts']!=b['layouts'] or a['chunks']!=b['chunks'] or b['requested_capacity']!=b['readouts']['end']['aggregate_capacity']:
        raise ValueError('Two arms differ in layouts, replay length, or requested PhysX capacity')
    out=dict(sampled_board_saving_gib=round(a['sample_peak_gib']-b['sample_peak_gib'],4),
             default_peak_gib=a['sample_peak_gib'],candidate_peak_gib=b['sample_peak_gib'],
             default_step_s=a['step_s'],candidate_step_s=b['step_s'],chunks=a['chunks'],
             default_highwater=a['readouts']['end'],candidate_highwater=b['readouts']['end'],
             baseline_overflow=overflow_logs(base_worker),candidate_overflow=overflow_logs(candidate_worker),
             same_stage_steps=True,same_rewards_success_counts_and_end=True,max_joint_state_error=0.,
             max_position_error_mm=0.,max_orientation_error_deg=0.,sampled_camera_mae={})
    out['worker_saving_gib'] = {
        label: a['worker_used_gib'][label] - b['worker_used_gib'][label]
        for label in ('reset','end')
        if label in a.get('worker_used_gib',{}) and label in b.get('worker_used_gib',{})
    }
    with np.load(base_worker/'physx-trace.npz',allow_pickle=False) as x,np.load(candidate_worker/'physx-trace.npz',allow_pickle=False) as y:
        if set(x.files)!=set(y.files):
            raise ValueError('Replay arrays differ in keys')
        for key in x.files:
            left,right=x[key],y[key]
            if left.shape!=right.shape:
                raise ValueError(f'Unmatched shape at {key}')
            if key.endswith('images'):
                delta=np.abs(left.astype(np.float32)-right)
                if key.endswith('wrist_images') and delta.ndim==5:
                    out['sampled_camera_mae'][key]=[float(delta[:,i].mean()) for i in range(delta.shape[1])]
                else:
                    out['sampled_camera_mae'][key]=float(delta.mean())
            elif key.endswith('_poses'):
                dist=np.linalg.norm(left[...,:3]-right[...,:3],axis=-1).max()*1000
                q,r=left[...,3:],right[...,3:]
                dot=np.abs(np.sum(q*r,axis=-1))/(np.linalg.norm(q,axis=-1)*np.linalg.norm(r,axis=-1))
                deg=np.degrees(2*np.arccos(np.clip(dot,0,1))).max()
                if not np.isfinite(dist+deg):
                    raise ValueError('Nonfinite bottle transforms')
                out['max_position_error_mm']=max(out['max_position_error_mm'],float(dist))
                out['max_orientation_error_deg']=max(out['max_orientation_error_deg'],float(deg))
            elif key.endswith('_states'):
                out['max_joint_state_error']=max(out['max_joint_state_error'],float(np.abs(left-right).max()))
            elif key.endswith('_stage_steps'):
                out['same_stage_steps'] &= np.array_equal(left,right)
            else:
                out['same_rewards_success_counts_and_end'] &= np.array_equal(left,right)
    return out
