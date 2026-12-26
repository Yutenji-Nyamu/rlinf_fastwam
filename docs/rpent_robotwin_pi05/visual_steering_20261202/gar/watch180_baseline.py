"""Ablation on exactly the episodes whose first action was changed or interrupted.
Independent branch. Native 100-action inference on card 6. No preview, intervention or goal.
"""
from pathlib import Path
import sys,json,os
Z=Path(__file__).resolve().parent
G=Z.parents[1]
B=G.parents[2]
D=G/'eval174ext'
OPS=B/'ops'
N=G/'native141'
sys.path[:0]=[str(N),str(OPS),str(D)]
from watch180_replay import rows,key,read,H
class Direct:
    def __init__(self,ep):self.ep=ep
    def plan(self,obs,budget):return dict(channel=self.channel,budget=4,phase='proposal',available=0,goals=[])
    def consider(self,req,packed,result,actions):return req,result,actions
    def stop(self,step):return False
    def record(self,*a):pass
    def close(self):pass

def stage(root):
    root.mkdir()
    jobs=[d for d in rows()if d['model']==90000]
    assert len(jobs)==40 and len({key(d)for d in jobs})==40
    entries=[];tasks=[]
    for channel in range(5,9):
        base=H/(('runtime-'if channel==5 else'runtime175-')+'global_step_90000')
        ref=read(base/'plan.json')
        old=next(e for e in ref['entries'] if e['budget']==channel)
        label=Path(old['out']).parents[1].name
        selected=[d for d in jobs if d['label']==label]
        target=root/f'k{channel}'
        target.mkdir()
        code=(base/target.name/'episode119.py').read_text()
        assert code.count('from verify148 import Controller')==1
        code=code.replace('from verify148 import Controller','from watch180_baseline import Direct as Controller')
        assert f'self.gar119.channel={channel}' in code
        compile(code,'episode119.py','exec')
        (target/'episode119.py').write_text(code)
        out=root/'rollouts'/label/'formal/A'
        out.mkdir(parents=True)
        entries.append(dict(budget=channel,out=str(out),ref=None,n=len(selected)))
        tasks.extend((channel,d['seed'])for d in selected)
    assert len(tasks)==40
    # Keep similar styles together to share native policy batches.
    lanes=[tasks[i::12] for i in range(12)]
    cfg=dict(lanes=lanes,entries=entries,model=ref['model'],port=63180)
    (root/'plan.json').write_text(json.dumps(cfg))
    return cfg
def worker(root,card,idx):
    import group141
    cfg=read(root/'plan.json')
    assert card==6 and os.environ['CUDA_VISIBLE_DEVICES']=='6'
    for k,seed in cfg['lanes'][idx]:
        plan=dict(cfg,entries=[e for e in cfg['entries'] if e['budget']==k],lanes=[[[seed]]])
        group141.worker(root,card,0,plan)
def execute(root):
    import group141
    from eval142 import adapt
    run=adapt(group141.execute,[
        ("HERE/'resident141.py'",repr(str(D/'eval142_policy.py'))),
        ("HERE/'group141.py'",repr(str(Path(__file__).resolve()))),
        ("for card in q.CARDS:","for card in (6,):"),
        ("card=5+lane%2","card=6"),
        ("sum(len(s) for l in cfg['lanes'] for s in l)","item['n']")])
    assert os.environ['CUDA_VISIBLE_DEVICES']=='6'
    cfg=stage(root)
    print('direct',[(r['budget'],r['n'])for r in cfg['entries']],flush=True)
    run(root,cfg,str(OPS))
if __name__=='__main__':
    if sys.argv[1]=='worker':worker(Path(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]))
    else:execute(Z/sys.argv[1])
