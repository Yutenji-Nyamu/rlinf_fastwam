"""Avoid inspecting the same base proposal twice. Offline CPU check, no online changes."""
from pathlib import Path
import contextlib,io,json,time,sys,gc,os,numpy as np
H=Path(__file__).resolve().parent

def from_preview(history,proposal,start):
    from verify148 import metrics
    r=np.asarray(history[start+1:])
    assert 0<len(r)<=len(proposal)
    return metrics(history[start],r,proposal)

def run(sim,folder,event):
    from reactive142 import Preview
    from verify148 import simulate,verdict
    k=event['seed'];t=event['start']
    with np.load(folder/'executed142.npz')as z:
        past=z['issued14'][:t].astype(float)
    q=np.load(folder/f'proposal-{t:04d}.npy').astype(float)
    a=Preview(sim,k)
    a.ep,_=a.restore([])
    task=a.ep.task
    a.contact=sim['touched'](task,[task.object,task.cabinet])
    a.history=[a.sample()]
    for c in past:
        task.take_action(c.copy(),action_type='qpos');a.history.append(a.sample())
    current=a.history[t][:6].copy()
    for c in q:
        task.take_action(c.copy(),action_type='qpos');a.history.append(a.sample())
        if task.eval_success:break
    # In the deployed preview, the existing simulator is already at the end of this q.
    a.used=np.concatenate((past,q[:len(a.history)-t-1]))
    before=time.perf_counter()
    base=from_preview(a.history,q,t)
    after=time.perf_counter()
    again=simulate(a,past,current,q)
    end=time.perf_counter()
    reported=event['attempts'][0]
    assert base==again==reported['metrics'],(k,t,base,again,reported)
    assert verdict(event['decision']['route'],base)==reported['why']
    return dict(seed=k,start=t,repeat_s=round(end-after,6),reuse_ms=round((after-before)*1000,5),fields=len(base))

if __name__=='__main__':
    from cabinet_preview75 import api
    sim=api()
    root,=(H.parent/'one-selection149front').glob('rollouts/*/formal/A')
    tests=[(f.parent,e)for f in sorted(root.glob('seed-*/reaction.jsonl'))
           for e in map(json.loads,f.read_text().splitlines()) if e['extra_calls'] and e['attempts'][0]['mode']=='original']
    assert len(tests)==18
    out=[]
    for f,e in tests[int(sys.argv[2])::int(sys.argv[3])]:
        with contextlib.redirect_stdout(io.StringIO()):r=run(sim,f,e)
        out.append(r)
        print('rechecked',r,flush=True)
        gc.collect()
    (H/f'reuse151-{sys.argv[2]}.json').write_text(json.dumps(out))
    os._exit(0)
