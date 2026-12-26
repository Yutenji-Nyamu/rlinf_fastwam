"""Verify scene-local reuse of dynamics and planner values on the real recording path."""
from preview182 import *
from select182 import trajectory
import hashlib,contextlib
def run(t,item,opt,planner):
    data=np.load(trajectory(item))
    meta=read(root(t,item['i'])/'meta.json')
    ep=make(t,item['seed'],meta['params'])
    task=ep.task
    assert task.get_info()==meta['params']
    raw=task._update_render
    test=activate(task,planner)if opt else lambda:None
    assert raw==task._update_render
    dig=hashlib.sha256()
    seconds=0.
    def stamp():
        q,w=world(ep);st=state(ep)
        for a in [q,w]+[st[x]for x in ('arm_qpos_real12','left_tcp_pose','right_tcp_pose')]:
            dig.update(np.array(a).tobytes())
        for c in (task.robot.left_camera,task.robot.right_camera):
            dig.update(c.get_pose().to_transformation_matrix().tobytes())
        for key in objects[t]:
            dig.update(getattr(task,key).get_pose().to_transformation_matrix().tobytes())
    stamp()
    for k,v in enumerate(data['act']):
        assert not task.eval_success
        start=time.monotonic()
        with patch.object(task,'_update_render',test):
            task.take_action(v.copy(),action_type='qpos')
        seconds+=time.monotonic()-start
        stamp()
    assert task.eval_success and task.take_action_cnt==len(data['act'])
    for _ in range(200):task.scene.step()
    stamp()
    assert task.check_success()
    close(ep);gc.collect()
    return seconds,dig.hexdigest()

def main(t):
    from sim_cpu79 import prepare_physics
    prepare_physics();init()
    from fast156 import PlannerCache
    planner=PlannerCache()
    pool=[r for r in read(A/'study.json')['items']if r['t']==t]
    chosen=['fast','careful','lift_high','altitude','wrist','approach_repair']
    if t>=3:chosen+=['reverse'if t==3 else'scanner_first']
    results=[]
    for j,name in enumerate(chosen):
        item=next(r for r in pool if r['mode']==name)
        with open(os.devnull,'w') as quiet,contextlib.redirect_stdout(quiet):
            vals={flag:run(t,item,flag,planner)for flag in [j%2,1-j%2]}
        row=dict(task=t,key=item['key'],steps=item['n'],ref=vals[0][0],fast=vals[1][0],
                 matched=vals[0][1]==vals[1][1],checksum=vals[1][1],hits=planner.hits,calls=planner.calls)
        results.append(row)
        write(A/f'step-test-{t}.json',results)
        print(row,flush=True)
        assert row['matched']
if __name__=='__main__':
    try:main(int(sys.argv[1]));os._exit(0)
    except Exception:traceback.print_exc();os._exit(1)
