"""Replay the old prefix and the accepted teacher through exactly the online router."""
import numpy as np
from cabinet_route112 import Drawer112, forecast
from cabinet_pool111_replay import annotate


def trial112(sim,item,dst,reference,ref_x,cal):
    seed,tag,cut,branch=item
    folder=sim['EVALUATION']/tag/'formal/A'/f'seed-{seed}'
    routers=[]
    samples=[]
    def restore(k):
        ep=sim['restore'](k)
        task=ep.task
        router=Drawer112(task,k,predict=lambda s,a:forecast(sim,s,a))
        routers.append(router)
        act=task.take_action
        positions=[]
        def replay(cmd,*args,**kwargs):
            start=len(router.tape)
            if start in (0,50)and start<cut and not router.active:
                with np.load(folder/f'input-{start:04}.npz')as f:chunk=f['actions'].copy()
                router.plan(start,sim['points'](task),ep.env._robot_state(ep.sub),chunk)
            if start==cut and router.brake is not None:
                template=np.zeros((50,14))
                router.plan(start,sim['points'](task),ep.env._robot_state(ep.sub),template)
                positions.extend(list(template[:16]))
            if positions:
                np.testing.assert_array_equal(positions.pop(0),cmd)
            out=act(cmd,*args,**kwargs)
            state=ep.env._robot_state(ep.sub)
            router.after(start+1,sim['points'](task),state,cmd,np.empty((0,14)))
            samples.append(np.asarray(state['qpos_target14'],np.float32).copy())
            return out
        task.take_action=replay
        return ep
    row=annotate(dict(sim,restore=restore),folder,reference,ref_x,cal,seed,cut,16 if branch=='left'else 35,branch)
    actor=routers[0]
    row['events112']=actor.events
    row['spans112']=actor.spans
    row['matched']=False
    if actor.spans:
        v=actor.spans[0]
        row['matched']=(v['entry']==cut and v['stop']==row['supervision'][1] and
                        v['start']==cut+(16 if branch=='left'else 0))
        import hashlib
        row['cut_sha256']=hashlib.sha256(np.asarray(samples[v['start']:v['stop']]).tobytes()).hexdigest()
    return row

if __name__=='__main__':
    import json,sys,os
    from cabinet_preview75 import api
    sim=api()
    dest=sim['EVALUATION']/'cabinet-joint93-mix108b-36000-40000-34500-cabinet-train-origin192-v1/formal/A'
    from pathlib import Path
    import vision107
    ref=dict(json.loads(Path(sys.argv[3]).read_bytes()))[0]
    cal=json.loads(Path(vision107.__file__).with_suffix('.json').read_bytes())['calibration']
    x=sim['read'](sim['B']/'public/cabinet-train-origin192-v1.json')['by_seed']['0']['initial_xyz'][1][0]
    entries=json.loads(Path(sys.argv[4]).read_bytes())
    items=[(r['seed'],r['source'],r['cut'],r['arm']) for r in entries
           if 'mix108b' in r['source'] or (r['stable'] and r['arm']=='right' and r['seed']!=892)]
    for item in items[int(sys.argv[1])::int(sys.argv[2])]:
        print(json.dumps(trial112(sim,item,dest,ref,x,cal)),flush=True)
    os._exit(0)
