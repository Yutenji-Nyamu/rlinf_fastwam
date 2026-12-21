"""Exercise the actual cache, current policy unpacking, log routing and resident launcher on archived calls."""
import tempfile, json, os, sys
from pathlib import Path
from types import SimpleNamespace
from time import monotonic
import numpy as np
from resident141 import Pool, infer, REQ, key

def launch_check(root):
    trace=[]
    def fake(stack,cmd,port,log):
        trace.append('start')
        stack.callback(trace.append,'stop')
        return port,SimpleNamespace(poll=lambda:None),log
    p=Pool(fake,root,root)
    for i in range(3):
        model=root/str(i)
        model.mkdir()
        for k in range(5):
            os.environ['GAR_BUDGET']=str(k)
            for port in [15,16]:
                metrics=str(model/f'{k}-{port}.jsonl')
                p.start(None,['python','gar_policy119.py',str(port),'policy','--model-path',
                    str(model),'--metrics',metrics],port,None)
                assert json.loads((root/f'active-{port}.json').read_bytes())==dict(metrics=metrics,budget=k)
    p.close()
    assert trace.count('start')==trace.count('stop')==6
    return trace.count('start')

def mixed(folder):
    # Interleave two PC clients as the FIFO queue would, preserving per-row routing.
    service=SimpleNamespace(memo141={},batch_id=0)
    plan=dict(routes={str(i):str(folder/f'k{i}.jsonl') for i in range(5)})
    trace=[]
    def predict(rows):
        k=int(os.environ['GAR_BUDGET'])
        assert service.metrics.name==f'k{k}.jsonl'
        assert all(r[REQ]['gar']['budget']==k for r in rows)
        trace.append(k)
        return [r[REQ]['call'] for r in rows]
    rows=[{REQ:dict(gar=dict(budget=i%5),call=i+3)} for i in range(16)]
    assert infer(service,rows,predict,None,plan)==list(range(3,19))
    assert trace==list(range(5))
    return len(rows)

def archive(folder,g):
    import gar_policy119 as policy
    selection=g/'guided-selection'
    specs=json.loads((selection/'candidates.json').read_bytes())
    folders={(s['step'],s['budget']):selection/'rollouts'/s['label']/'formal/A' for s in specs}
    assert len(folders)==15
    count=matched=total=0
    latency=[]
    for step in sorted({s['step'] for s in specs}):
        stub=SimpleNamespace(memo141={},batch_id=0)
        for k in [3,4]:
            d=folders[step,k]
            seeds=sorted(d.glob('seed-*'))
            assert len(seeds)==192
            for start in (0,50):
                for i in range(0,len(seeds),16):
                    rows,truth=[],[]
                    for case in seeds[i:i+16]:
                        chunk=json.loads((case/'chunks.jsonl').read_bytes().splitlines()[start//50])
                        request=dict(task='put_object_cabinet',seed=int(case.name[5:]),call=1+start//50,
                                     noise_seed=chunk['noise_seed'],gar=chunk['gar'])
                        with np.load(case/('input-%04d.npz'%start),allow_pickle=False) as a:
                            rows.append({REQ:request,'main_images':a['model_head'][None],
                                'wrist_images':a['wrists'][None],'extra_view_images':None,
                                'states':a['state'][None],'task_descriptions':[chunk['instruction']]})
                            truth.append(dict(action=a['actions'],gar_audit=chunk['gar_audit']))
                    def reference(items):
                        assert k==3 and items is rows
                        return truth
                    t=monotonic()
                    results=infer(stub,rows,reference,policy.unpack,dict(metrics=str(folder/'calls.jsonl'),budget=k))
                    if k==4:
                        latency.append(monotonic()-t)
                        count+=len(rows)
                        matched+=sum(np.array_equal(a['action'],b['action']) for a,b in zip(results,truth,strict=True))
                        assert all(r['gar_audit']['budget']==4 and r['request']['gar']['budget']==4 for r in results)
                        a=rows[0]; original=key(a)
                        for field in ('main_images','wrist_images','states'):
                            b=a[field].copy()
                            b.flat[0]=0 if b.flat[0] else 1
                            assert key(dict(a,**{field:b}))!=original
                        assert key(dict(a,task_descriptions=['other']))!=original
                        assert key(dict(a,**{REQ:dict(a[REQ],noise_seed=-1)}))!=original
                        assert key(dict(a,**{REQ:dict(a[REQ],gar=dict(a[REQ]['gar'],goals=[]))}))!=original
                    total+=len(rows)
    assert count==matched==1152
    return dict(inputs=total,cache_hits=count,matched=matched,median_lookup_ms_16=round(float(np.median(latency))*1000,3))

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(dict(mixed_rows=mixed(Path(tmp)),mock_service_launches=launch_check(Path(tmp)),**archive(Path(tmp),Path(sys.argv[1])))))
