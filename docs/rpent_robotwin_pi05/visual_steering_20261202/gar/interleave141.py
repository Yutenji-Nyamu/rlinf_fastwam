"""Feed real 44k/0..4 requests to one shared-service dispatcher, without model execution."""
from pathlib import Path
from types import SimpleNamespace
import json, os, sys, tempfile
import numpy as np
from resident141 import REQ, infer

def test(g):
    import gar_policy119 as policy
    sel = g/'guided-selection'
    labels = {r['budget']:r['label'] for r in json.loads((sel/'candidates.json').read_bytes())
              if r['step']==44000}
    assert len(labels)==5
    service = SimpleNamespace(memo141={},batch_id=0)
    seen, exact, simulated, hits, mixed = 0,0,0,0,0
    with tempfile.TemporaryDirectory() as root:
        routes={str(i):str(Path(root)/f'requests{i}.jsonl') for i in labels}
        for seed in (553,61,1258,1176,1008,563,1873,1519):
            traces=[]
            for k in range(5):
                case=sel/'rollouts'/labels[k]/'formal/A'/f'seed-{seed}'
                timeline=[]
                for call,raw in enumerate((case/'chunks.jsonl').read_bytes().splitlines(),1):
                    chunk=json.loads(raw)
                    req=dict(task='put_object_cabinet',seed=seed,call=call,
                             noise_seed=chunk['noise_seed'],gar=chunk['gar'])
                    with np.load(case/f'input-{(call-1)*50:04d}.npz',allow_pickle=False) as a:
                        row={REQ:req,'main_images':a['model_head'][None],
                             'wrist_images':a['wrists'][None],'extra_view_images':None,
                             'states':a['state'][None],'task_descriptions':[chunk['instruction']]}
                        timeline.append((row,dict(request=req,action=a['actions'],gar_audit=chunk['gar_audit'])))
                traces.append(timeline)
            for i in range(max(map(len,traces))):
                # Each mock call contains different guidance counts for the same seed.
                batch=[t[i] for t in traces if i<len(t)]
                answers={id(r):a for r,a in batch}
                def predict(rows):
                    nonlocal simulated
                    requests=[row[REQ] for row in rows]
                    policy.unpack(requests)
                    assert str(service.metrics)==routes[os.environ['GAR_BUDGET']]
                    simulated+=len(rows)
                    return [answers[id(row)] for row in rows]
                seen+=len(batch)
                mixed+=int(len(batch)>1)
                output=infer(service,[r for r,_ in batch],predict,policy.unpack,dict(routes=routes))
                for (row,ans),res in zip(batch,output,strict=True):
                    assert row[REQ]==res['request']
                    assert ans['gar_audit']==res['gar_audit']
                    assert np.array_equal(ans['action'],res['action'])
                    exact+=1
        f=Path(routes['4'])
        hits=sum(len(json.loads(line)['requests']) for line in f.read_bytes().splitlines())
        assert seen==simulated+hits==exact and hits==16
    return dict(budgets=5,seeds=8,mixed_batches=mixed,rows=seen,archived_responses=simulated,
                matched=exact,hits=hits)

if __name__=='__main__':
    print(json.dumps(test(Path(sys.argv[1]))))
