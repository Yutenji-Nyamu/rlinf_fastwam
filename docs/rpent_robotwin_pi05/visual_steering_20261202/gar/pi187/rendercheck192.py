"""Paired native toolkit replay using precisely the same hook as the pending baseline."""
import speed192 as pilot, frames192 as f
from speed192 import np,n,sys,Path,ThreadPoolExecutor,subprocess,time
import json,os
root=pilot.D.parent/'compact'
cases=[(5,2,160),(6,1,36)]
def variant(card,t,seed,fast,tape=None):
    cfg=next(c for c in n.panel()if (c['t'],c['s'])==(t,seed))
    target=root/f'{card}-{int(fast)}'
    target.mkdir(exist_ok=True,parents=True)
    pilot.D=root/'scratch'
    _,cmd=pilot.build(cfg,card,False)
    src=f.program(cmd)
    old=pilot.D/str(card)/str(False)
    body=src.replace(str(old),str(target))
    # The control path keeps original rendering. The only difference is how the toolkit reads images.
    assert str(target)in body and 'fast=False' in body
    hook=f.code(cfg['limit'])if fast else '    frame_stat={}\n'
    body=body.replace('    snap()\n    for record in logged:',hook+'    snap()\n    for record in logged:')
    body=body.replace("timing=dict(durations),","stats=frame_stat,timing=dict(durations),")
    body=body.replace("        snap()\n    assert len(trace)", "        snap()\n        if len(trace)>=60:break\n    assert len(trace)")
    if tape is not None:
        # Reuse the original 14-D commands on the same robot, in their original tool boundaries.
        preamble="    qref=np.load("+repr(str(tape))+")['inputs']\n"
        branch="""        if endstep==start:
            result=kit.execute_tool(c['tool'],c['args'])
        else:
            stop=min(len(qref),endstep)
            segment=qref[start:stop]
            assert stop>start
            offset=7 if np.ptp(segment[:,:7],axis=0).max()==0 else 0
            updates=[dict(arm='right' if offset else 'left',arm_qpos=u[offset:offset+6],gripper=float(u[offset+6])) for u in segment]
            result=kit._primitives.apply_qpos_updates(updates)
            assert np.array_equal(np.asarray(targets),qref[:stop])
"""
        if tape.parent.parent!=root.parent/'compact':raise ValueError('unexpected tape')
        if root.name=='toolcheck':
            # Go through the real tool dispatcher so its cached observation and history advance.
            # Replace only the IK planner's waypoint values, leaving camera/physics/recording live.
            preamble+="""    saved_apply=kit._primitives.apply_qpos_updates
    def frozen(updates):
        start=len(trace)
        stop=start+len(updates)
        assert stop==endstep and stop<=len(qref)
        seq=[]
        for row,v in zip(updates,qref[start:stop]):
            o=0 if row['arm']=='left' else 7
            q=dict(row)
            if 'arm_qpos'in q:q['arm_qpos']=v[o:o+6]
            if 'gripper'in q:q['gripper']=float(v[o+6])
            seq.append(q)
        return saved_apply(seq)
    kit._primitives.apply_qpos_updates=frozen
"""
            branch="""        result=kit.execute_tool(c['tool'],c['args'])
        assert np.array_equal(np.asarray(targets).reshape(-1,14),qref[:endstep])
"""
        body=body.replace('    snap()\n    for record in logged:',preamble+'    snap()\n    for record in logged:')
        body=body.replace("        result=kit.execute_tool(c['tool'],c['args'])\n",branch)
        assert ('segment=qref' in body or 'apply_qpos_updates=frozen' in body) and 'qref=np.load' in body
        compile(body,'fixed','exec')
    f.replace(cmd,src,body)
    assert 'stats=frame_stat' in body
    if (target/'timing.json').exists()or sys.argv[1]=='check':return
    with (target/'run.log').open('ab')as log:
        started=time.time()
        v=subprocess.run(cmd,cwd=n.B/'rpent',stdin=subprocess.DEVNULL,stdout=log,stderr=log,timeout=345)
        print(card,t,fast,v.returncode,round(time.time()-started,2),flush=True)
        assert v.returncode==0
def compare(card,t,seed):
    dirs=[root/f'{card}-{i}'for i in [0,1]]
    a,b=[n.read(d/'timing.json')for d in dirs]
    x,y=[np.load(d/'arrays.npz')for d in dirs]
    eq={k:np.array_equal(x[k],y[k]) for k in ('inputs','traj')}
    eq['views']=a['frames']==b['frames']and all(len(r)==3 for r in a['frames'])
    eq['tools']=[i[:3]for i in a['blocks']]==[i[:3]for i in b['blocks']]
    timing=lambda z:dict(step=z['timing']['step'],obs=z['timing']['get_obs'],readouts=z['counts']['get_obs'],
                            tool=sum(i[-1]for i in z['blocks']),**z['stats'])
    base,fast=timing(a),timing(b)
    result=dict(task=t,seed=seed,rows=len(x['traj']),observations=len(a['frames']),match=eq,base=base,optimized=fast)
    import numpy as np2
    tapes=list(dirs[1].glob('tool-*/qpos192.jsonl'))
    eq['archive']=len(tapes)==1 and np.array_equal(
        np2.asarray([json.loads(v)for v in tapes[0].read_text().splitlines()]).reshape(y['inputs'].shape),y['inputs'])
    print(result,flush=True)
    n.save(dirs[0]/'compare.json',result)
    return all(eq.values())and len(x['traj'])>=40 and fast['skipped']>0 and fast['step']<base['step']and fast['tool']<base['tool']
if __name__=='__main__':
    assert sys.argv[1] in ('check','test')
    f.check()
    if sys.argv[1]=='test':
        from early189 import h,idle
        assert h.curr()['name']=='pi187_recovery192' and h.owner()
        idle()
    def sequential(card,t,seed):
        for fast in (card==6,card==5):variant(card,t,seed,fast)
    with ThreadPoolExecutor(2)as pool:
        jobs=[pool.submit(sequential,*c)for c in cases]
        for j in jobs:j.result()
    if sys.argv[1]=='test':
        results=[compare(*c)for c in cases]
        assert all(results)
        n.save(root/'validated.json',dict(cases=cases,strict=results,at=time.time()))
    print('rendercheck',sys.argv[1],flush=True)
    # A one-time serial follow-up can use the same handoff, avoiding a second reload.
    if sys.argv[1]=='test' and (root.parent/'finish-at-115000').exists():
        with (root.parent/'again2.log').open('ab')as log:
            subprocess.run([sys.executable,'-Bu',Path(__file__).with_name('again192.py'),'continue'],
                           stdout=log,stderr=log,check=True)
