"""Read official cabinet checkpoints on disk. No renderer, replay or simulator is invoked."""
import json
from collections import defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np

# Union of all three recovery pools in cabinet-76.json, records.*.episodes[*].seed.
RECOVERY = {61, 70, 223, 281, 563, 658, 819, 877, 929, 940, 964, 1008, 1097, 1176, 1242, 1471, 1681, 1805, 1842, 1895, 1954}


def read(path):
    return json.loads(path.read_bytes())


def measurements(path):
    with np.load(path/'scorer.npz') as run:
        return run['step_xyz_tcp_grip_qpos']


def trajectory(path):
    chunks = [json.loads(x) for x in (path/'chunks.jsonl').read_text().splitlines()]
    return [[k, next(g)['start']] for k, g in groupby(chunks, key=lambda x: x['route'][0])]


def detail(path, route):
    info = read(path/'slot-events.json')
    h = measurements(path)
    contact = np.array(info['contacts'])
    assert len(h) == len(contact)
    lift = h[:, 3]-h[0, 3]
    travel = h[0, 5]-h[:, 5]
    xy = h[:, 1:3]-h[:, 4:6]
    late = route[1][1] if len(route)>1 else 0
    rel = np.flatnonzero((h[:,13]>.8) & (np.arange(len(h))>lift.argmax()))
    fields = dict(route=route, events=[[e['kind'],e['step']] for e in info['events']],
                  lift_max_mm=round(float(1000*lift.max()), 1), lift_min_mm=round(float(1000*lift.min()), 1),
                  drawer_max_mm=round(float(1000*travel.max()), 1), drawer_final_mm=round(float(1000*travel[-1]),1),
                  left_two_finger_steps_after_entry=int((contact[late:,0]==3).sum()),
                  right_two_finger_steps=int((contact[:,1]==3).sum()),
                  last_xy_mm=(xy[-1]*1000).round(1).tolist())
    if len(rel):
        fields.update(open_after_peak_step=int(rel[0]+1), open_xy_mm=(xy[rel[0]]*1000).round(1).tolist())
    dist = np.linalg.norm(h[:,1:3]-h[0,1:3],axis=1)
    last_right = np.flatnonzero(contact[:,1]==3)
    falls = np.flatnonzero(lift<-.1)
    fields.update(travel_at_50_mm=round(float(dist[49]*1000), 1),
                  last_right_contact=int(last_right[-1]+1) if len(last_right) else None,
                  first_drop=int(falls[0]+1) if len(falls) else None,
                  right_tcp_y_change_after_contact_mm=round(float((h[-1,11]-h[last_right[-1],11])*1000),1) if len(last_right) else None)
    fields.update(preview=[[c['start'],c['alert']] for c in info['checks'] if c['kind']=='carry'])
    return fields


def carry_scan(path, seed, won):
    # Only use task blocks that were actually previewed for carrying. Interrupted
    # chunks lack the unexecuted suffix, so this is a diagnostic on executed prefixes.
    meta = read(path/'slot-events.json')
    starts = {check['start']: check['alert'] for check in meta['checks'] if check['kind']=='carry'}
    checked, high = 0, []
    if not starts:
        return checked, high
    h = measurements(path)
    for chunk in map(json.loads, (path/'chunks.jsonl').read_text().splitlines()):
        s, e = chunk['start'], chunk['end']
        if s not in starts or chunk['route'][0]!='task' or e-s<3:
            continue
        checked += 1
        # Each step in scorer is the state after executing the action at that step.
        state=h[s-1:e]
        delta=np.diff(state[:,1:3],axis=0)
        tcp=np.diff(state[:,7:9],axis=0)
        closed=state[1:,21]<.2
        if not np.any(closed):
            continue
        jump=np.linalg.norm(delta,axis=1)*closed
        slip=np.linalg.norm(delta-tcp,axis=1)*closed
        if max(jump.max(), slip.max())>.06:
            risk=np.flatnonzero(slip>.06)
            first={}
            if len(risk):
                ix=int(risk[0])
                first.update(first_slip_step=int(state[ix+1,0]), first_slip_mm=round(float(slip[ix]*1000),1),
                             first_slip_contacts=[row[0] for row in meta['contacts'][s+ix-1:s+ix+2]])
            high.append(dict(seed=seed, won=won, start=s, alert=starts[s], **first,
                            contact_at_second=meta['contacts'][s+1][0],
                            max_jump_mm=round(float(jump.max()*1000),1),
                            max_jump_step=int(state[jump.argmax()+1,0]),
                            max_slip_mm=round(float(slip.max()*1000),1),
                            max_slip_step=int(state[slip.argmax()+1,0]),
                            slip_after_second_mm=round(float(slip[2:].max()*1000),1)))
    return checked, high


def compare(root):
    dirs = {}
    for role,p,r,a in [('early',36000,36000,36000), ('final',40000,40000,40000), ('best',32500,38000,34500)]:
        for sub,tag in [('placement75',p), ('retry75',r), ('prevent75',a), ('joint93',f'{p}-{r}-{a}')]:
            dirs[f'{sub}-{role}'] = root/f'cabinet-{sub}-{role}-{tag}-cabinet-train-origin192-v1'/'formal/A'
    book = {}
    overall = {}
    tracked = {70, 281, 819, 877, 892, 940, 964, 1008, 1176, 1519, 1954}
    for group, folder in dirs.items():
        records = {}
        chunks, flags = 0, []
        counts = defaultdict(list)
        for path in folder.glob('seed-*/result.json'):
            row=read(path)
            k=row['seed']
            assert k not in records
            seq=trajectory(path.parent)
            if group.startswith("joint93"):
                n, high=carry_scan(path.parent, k, row["native_success"])
                chunks+=n
                flags.extend(high)
            for name in set(x[0] for x in seq):
                counts[name].append(k)
            records[k]=dict(won=row['native_success'],steps=row['steps'],calls=row['calls'],path=path.parent,route=seq)
        book[group]=records
        failures=sorted(k for k,v in records.items() if not v['won'])
        overall[group]=dict(total=len(records),successful=len(records)-len(failures),failed=failures,
                            steps=sum(v['steps'] for v in records.values()),calls=sum(v['calls'] for v in records.values()),
                            routes={name:dict(seeds=sorted(seeds),wins=sum(records[k]['won'] for k in seeds))
                                    for name,seeds in counts.items() if name!='task'})
        if chunks:
            overall[group]["scan"]=dict(checked=chunks, high=sorted(flags, key=lambda x: (x["seed"],x["start"])))
        outside = records.keys() - RECOVERY
        overall[group]["outside_recovery"]=dict(total=len(outside), successful=sum(records[k]['won'] for k in outside),
                                                   failed=sorted(k for k in outside if not records[k]['won']))
    focus = {}
    for name,rows in book.items():
        if not name.startswith('joint93'):continue
        focus[name]={}
        for k in sorted(tracked & rows.keys()):
            rec=rows[k]
            stat=detail(rec['path'],rec['route'])
            stat.update(won=rec['won'],steps=rec['steps'])
            h=measurements(rec['path'])
            prefix={}
            for reference in ['placement75-early','joint93-final','joint93-best','prevent75-best','retry75-best','retry75-early','retry75-final']:
                if reference==name or k not in book[reference]:continue
                other=measurements(book[reference][k]['path'])
                n=min(len(h),len(other))
                mismatch=np.flatnonzero(np.any(h[:n]!=other[:n],axis=1))
                prefix[reference]='all' if not len(mismatch) and len(h)==len(other) else int(mismatch[0]) if len(mismatch) else n
            stat['identical_first_steps']=prefix
            focus[name][k]=stat
    return dict(recovery_seeds=sorted(RECOVERY), runs=overall, selected=focus)


if __name__=='__main__':
    import sys
    print(json.dumps(compare(Path(sys.argv[1])), sort_keys=True, indent=2, ensure_ascii=False))
