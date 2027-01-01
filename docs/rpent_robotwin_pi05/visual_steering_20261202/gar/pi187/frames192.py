"""Read the three cameras only at the last update of a native action primitive."""
import ast,inspect
def attach(kit,runtime,limit,compact=False,archive=None):
    rig=runtime.venv
    task=runtime._sub_env(0).task
    primitives=kit._primitives
    apply=primitives.apply_qpos_updates
    original=rig.get_obs
    # Never do an extra read before the first command. Even a read can advance the wrapper.
    cached=None
    if archive is not None:
        import json
        step=runtime.step
        def record(*args,**kw):
            a=args[0] if args else kw['action']
            val=step(*args,**kw)
            with archive.open('a',encoding='utf8') as out:
                out.write(json.dumps(a.tolist() if hasattr(a,'tolist')else list(a))+'\n')
            return val
        runtime.step=record
    stat=dict(calls=0,skipped=0,last=0)
    def run(updates):
        nonlocal cached
        # All control decisions use current qpos and state from info, independent of this image.
        saving=primitives._recording
        if len(updates)<2 or (saving and not compact) or rig.get_obs!=original:
            return apply(updates)
        remain=len(updates)
        def read(*args,**kwargs):
            nonlocal remain,cached
            remain-=1
            if remain>0 and cached is not None and not task.eval_success and task.take_action_cnt<limit:
                if saving:primitives._recording=False
                stat['skipped']+=1
                return cached
            if saving:primitives._recording=True
            stat['last']+=1
            cached=original(*args,**kwargs)
            return cached
        stat['calls']+=1
        rig.get_obs=read
        try:return apply(updates)
        finally:
            rig.get_obs=original
            primitives._recording=saving
    primitives.apply_qpos_updates=run
    return stat

def program(cmd):
    return ast.literal_eval(next(k.value for k in ast.parse(cmd[-1]).body if isinstance(k,ast.Assign) and getattr(k.targets[0],'id',None)=='program'))
def replace(cmd,old,new):
    compile(new,'native-worker','exec')
    assert cmd[-1].count(repr(old))==1
    cmd[-1]=cmd[-1].replace(repr(old),repr(new))
    return cmd
def code(limit):
    source='\n'.join('    '+line if line else '' for line in inspect.getsource(attach).splitlines())
    return source + f"\n    frame_stat=attach(kit,runtime,{int(limit)},compact=not kit._dashboard_events.enabled,archive=out/'qpos192.jsonl')\n"
def enable(cmd,limit):
    body=program(cmd)
    marker='    obs(None)\n    while True:'
    assert body.count(marker)==1
    return replace(cmd,body,body.replace(marker,code(limit)+marker))
def check():
    from types import SimpleNamespace
    task=SimpleNamespace(eval_success=False,take_action_cnt=0)
    rig=SimpleNamespace(get_obs=lambda:task.take_action_cnt)
    env=SimpleNamespace(venv=rig,_sub_env=lambda n:SimpleNamespace(task=task))
    def execute(actions):
        for step in actions:
            task.take_action_cnt+=1
            if step=='error':raise ValueError
            if step=='success':task.eval_success=True
            view=rig.get_obs()
            if task.eval_success or task.take_action_cnt>=12:break
        return view
    k=SimpleNamespace(_primitives=SimpleNamespace(apply_qpos_updates=execute,_recording=False))
    stats=attach(k,env,12)
    run=k._primitives.apply_qpos_updates
    assert run([0]*4)==4 and stats['skipped']==2
    assert run([0,'success',0])==6 and stats['skipped']==3
    task.eval_success=False
    try:run(['error',0]);raise AssertionError
    except ValueError:assert rig.get_obs()==7
    k._primitives._recording=True
    assert run([0,0])==9 and stats['skipped']==3
    k._primitives._recording=False
    assert run([0]*5)==12 and stats['skipped']==5
    k._primitives.apply_qpos_updates=execute
    k._primitives._recording=True
    task.take_action_cnt=0
    more=attach(k,env,12,compact=True)
    assert k._primitives.apply_qpos_updates([0]*6)==6 and k._primitives._recording
    assert more==dict(calls=1,skipped=4,last=2)
if __name__=='__main__':check();print('ok')
