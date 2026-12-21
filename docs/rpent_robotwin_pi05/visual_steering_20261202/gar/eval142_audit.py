"""Read-only protocol regression on converted M10 log records. No rescoring of M1."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json,sys,os,tempfile
import numpy as np
from eval142 import bind


def audit(a,root):
    import eval142_policy,resident141,gar_policy119
    eval142_policy.adapt(resident141)
    # Replay a real K3 request twice. K4 inherits nonzero error only on an exact input match.
    old=root/'guided-selection'
    specs=a.q.read(old/'candidates.json')
    record=next(r for r in specs if r['budget']==3 and r['step']==44000)
    case=old/'rollouts'/record['label']/'formal/A/seed-553'
    chunk=json.loads((case/'chunks.jsonl').read_bytes().splitlines()[0])
    with np.load(case/'input-0000.npz')as w:
        data=dict(task_descriptions=[chunk['instruction']],main_images=w['model_head'],
                  wrist_images=w['wrists'],states=w['state'],extra_view_images=None)
        action=w['actions']
    req=dict(task=a.TASK,seed=553,call=1,noise_seed=chunk['noise_seed'],gar=chunk['gar'])
    data[resident141.REQ]=req
    with tempfile.TemporaryDirectory() as folder:
        svc=SimpleNamespace(memo141={},batch_id=0)
        route=dict(routes={str(k):str(Path(folder)/f'{k}.jsonl') for k in (3,4)})
        def first(rows):
            return [dict(action=action,gar_audit=dict(known_max_abs=.5))]
        def hit_only(rows):
            raise RuntimeError('Unnecessary calculation')
        resident141.infer(svc,[data],first,gar_policy119.unpack,route)
        req['gar']['budget']=4
        result=resident141.infer(svc,[data],hit_only,gar_policy119.unpack,route)[0]
        assert result['gar_audit']['known_max_abs']==.5 and result['gar_audit']['steps']==1
        req['noise_seed']+=1
        assert 'batch_id' not in resident141.infer(svc,[data],first,gar_policy119.unpack,route)[0]
        # Additional log channels use the K4 protocol and must never share K3 output.
        group=[]
        for ch in (5,6):
            route['routes'][str(ch)]=str(Path(folder)/f'{ch}.jsonl')
            row={**data,resident141.REQ:dict(req,gar=dict(req['gar'],channel=ch))}
            group.append(row)
        observed=[]
        def additional(rows):
            assert len(rows)==1
            gar_policy119.unpack([rows[0][resident141.REQ]])
            observed.append(svc.metrics.stem)
            return first(rows)
        resident141.infer(svc,group,additional,gar_policy119.unpack,route)
        assert observed==['5','6']

    real=Path.read_bytes
    n=0
    def protocol_only(path):
        # Inject a changed known endpoint and M1 metadata only in memory.
        value=real(path)
        if path.name=='initial.json':
            return json.dumps(dict(json.loads(value),denoising_steps=1)).encode()
        if not (path.name.startswith('batches-g') or path.name=='chunks.jsonl'):
            return value
        records=[]
        for row in map(json.loads,value.splitlines()):
            for r in row.get('requests',[row]):
                x=r['gar_audit']
                x.update(known_max_abs=.5 if x['count'] else 0.,steps=1)
            records.append(json.dumps(row).encode())
        return b'\n'.join(records)

    reports=[]
    for spec in specs:
        _,bank=a.q.cohort('formal',spec['label'])
        folder=old/'rollouts'/spec['label']/'formal/A'
        metrics=a.q.read(old/(spec['label']+'.json'))
        with patch.object(Path,'read_bytes',protocol_only):
            checked=a.audit(folder,bank,metrics)
            info=a.audit_guidance(folder,bank,spec['budget'],checked['calls'])
        assert info['max_error']==(.5 if spec['budget'] else 0.)
        assert all(v==metrics[k] for k,v in checked.items())
        n+=checked['calls']
        reports.append(metrics)
    summary=a.summarize(reports)
    print('AUDIT142',json.dumps(dict(protocol_only=True,rows=len(reports),
          total=summary['total_episodes'],calls=n,diagnostic=.5,
          exact_reuse=True,changed_noise_recomputed=True,extra_channels=observed)))


if __name__=='__main__':
    audit(bind(Path(sys.argv[1]))[0],Path(sys.argv[2]))
