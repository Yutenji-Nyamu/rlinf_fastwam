"""Read-only summary for the current 159 service. Run with the existing ops path."""
from pathlib import Path
from switch155 import read,M,G
from run152 import JOBS
import json,time,statistics as st
W=G/'handoff159';D=M/'dense158'
def r(path):
    return read(path) if path.is_file()else {}
def report():
    now=r(G.parents[1]/'queue.json')
    state=dict(priority=r(M/'queue159.json').get('status'),active=now.get('stage'),
               old_saved=r(JOBS/'gar154-one/retention118.json').get('latest'),
               capture=len(list(D.glob('*/pass.json'))),capture_target=390,
               paired=r(D/'capture.json').get('paired'),recovery=r(M/'receipts159.json').get('stabilized'),
               trials=r(M/'short158.json').get('trials'),chosen=r(W/'chosen.json').get('batch'),
               progress=r(W/'running.json').get('stage'),failed=r(W/'failed.json').get('step'))
    job=JOBS/'gar159-one'
    recipe=r(job/'recipe.json')
    if recipe:
        width=recipe['batch']
        ranks=[r(job/f'train143-{rank}.json') for rank in range(2)]
        if all(ranks):
            step=min(t['step']for t in ranks)
            state.update(step=step,checkpoint=r(job/'retention118.json').get('latest'),
                memory_reserved_gib=[round(t['reserved'],2)for t in ranks],
                live_peak_gib=[round(t['allocated'],2)for t in ranks],
                recent_hit=[t['cache']['recent_hits']for t in ranks],
                recent_total=[t['cache']['recent_batches']for t in ranks],
                conflicts=[t['cache']['conflicts']for t in ranks])
            if ranks[0]['step']==ranks[1]['step']:
                clock=[max(x)for x in zip(*(t['step_seconds']for t in ranks))]
                if clock:
                    state['compute_ms']=round(st.median(clock)*1000,2)
                    state['compute_windows_s']=round(width/st.median(clock),2)
    trial=r(W/'running.json')
    if state['active']=='gar159_train' and state.get('checkpoint',0) and state['checkpoint']>trial['resume']:
        state['wall_windows_s']=round((state['step']-trial['resume'])*trial['batch']/max(time.time()-trial['time'],1.),2)
    outputs=r(G/'style-selection159/selected152.json')
    state.update(verified_eval_groups=len(outputs),eval_target=19,publication=r(M/'public159.json').get('complete',False),
        public_files=len(r(M/'public159.json').get('files',{})),cpu_follow={f.name:read(f)['groups']for f in W.glob('*-follow.json')})
    return state
if __name__=='__main__':print(json.dumps(report(),ensure_ascii=False))
