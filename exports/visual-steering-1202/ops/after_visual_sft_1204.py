"""Paired held-out evaluation of original/SFT policies, then queued terminal GRPO.

One training run, two policy evaluations, same 50 tasks and 64 held-out seeds.
Evaluation failures stay failures; no teacher intervention or training reuse.
"""
import collections,json,os,runpy,subprocess,sys,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
PYTHON='/home/chenyiteng/venvs/rlinf-7d07-openpi-robotwin/bin/python'
AGENT='/data/chenyiteng/projects/rpent_robotwin_lingbotvla/.venv-robotwin/bin/python'
MODEL=Path('/data/chenyiteng/models/rlinf-native/sidney-pi05-robotwin-e49e2ab')

def read(p):return json.loads(p.read_text())
def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_suffix(p.suffix+'.next');q.write_text(json.dumps(x,indent=2));q.replace(p)

def main():
    if not (B/'terminal-grpo-queue.json').is_file():return
    checkpoint=Path('/data2/chenyiteng/visual-steering-20261202/sidney_visual/checkpoints/global_step_50000')
    assert read(checkpoint/'sft-complete.json')['step']==50000
    receipt=Path(os.environ['SFT_RECEIPT_DIR']) if os.environ.get('SFT_RECEIPT_DIR') else None
    if receipt:
        outcome=read(receipt/'outcome.json')
        assert outcome['cleanup_completed'] and outcome['exit_code']==0
        save(B/'sidney_visual-complete.json',dict(time=time.time(),config='sidney_visual',receipt=str(receipt)))
    # A small model view supplies the unchanged normalizer/conversion metadata;
    # full_weights stays at the completed SFT checkpoint (no weight duplication).
    view=B/'training/sidney_visual_policy';view.mkdir(exist_ok=True)
    targets={p.name:p for p in MODEL.iterdir() if p.is_dir() or p.suffix in ('.json','.model')}
    targets['actor']=checkpoint/'actor'
    for name,src in targets.items():
        dst=view/name
        if not dst.exists():dst.symlink_to(src,target_is_directory=src.is_dir())
        assert dst.resolve()==src.resolve()
    env={**os.environ,**read(B/'inference-environment.json')}
    sys.path.insert(0,str(Path.home()/'deployment-20261130/dojo-kit-reuse56'))
    from reuse_job import run_bound
    original_plan=read(B/'collection-queue.json')
    limits={x['task']:x['native_step_limit'] for x in original_plan['episodes']}
    episodes=[dict(task=t,seed=s,native_step_limit=limit) for t,limit in sorted(limits.items()) for s in range(200000,200064)]
    assert len(episodes)==3200 and len(limits)==50
    evaluations={}
    for policy,model in (('original',MODEL),('sft',view)):
        evaluation=B/f'evaluation-{policy}-queue.json'
        if not evaluation.is_file():
            plan={**original_plan,'episodes':episodes,'output':str(D/'evaluation'/policy),
                  'evaluation_only':True,'recover_after_each_task':False,'model_path':str(model),
                  'policy_rlinf_repo':str(B/'rlinf'),'enabled':True,
                  'sequence':['held-out task evaluation, no recovery'],
                  'comparison':'original versus one visual-language SFT; same held-out task seeds'}
            save(evaluation,plan)
        result_path=Path(read(evaluation)['output'])/'COLLECTION_COMPLETE.json'
        while not result_path.exists():
            save(B/'slot-11-visual-priority-1204/status.json',dict(time=time.time(),phase='VISUAL_50_TASK_EVALUATION',policy=policy,plan=str(evaluation)))
            try:
                run_bound([AGENT,'-uB',str(B/'inference/parallel_natural_collection.py'),'--plan',str(evaluation)],
                          env,str(B/'rpent'),B/f'evaluation-{policy}-{time.time_ns()}.log',54000)
            except (RuntimeError,subprocess.TimeoutExpired) as e:
                save(B/'sft-evaluation-retry.json',dict(time=time.time(),policy=policy,error=str(e)[-1000:]))
                time.sleep(30)
        result=read(result_path);assert result['complete']
        evaluations[policy]={(r['task'],r['seed']):r for r in result['episodes']}
    pre,post=evaluations['original'],evaluations['sft']
    tasks=[]
    for task in sorted({key[0] for key in post}):
        rows=[r for (t,_),r in post.items() if t==task]
        natural=[r for (t,_),r in pre.items() if t==task]
        valid=[r for r in rows if r['status'] in ('natural_success','natural_failure')]
        before=[r for r in natural if r['status'] in ('natural_success','natural_failure')]
        paired=[key for key in pre.keys() & post.keys() if key[0]==task and
                pre[key]['status'] in ('natural_success','natural_failure') and post[key]['status'] in ('natural_success','natural_failure')]
        tasks.append(dict(task=task,pre_success=sum(r['status']=='natural_success' for r in before),pre_valid=len(before),
            post_success=sum(r['status']=='natural_success' for r in valid),post_valid=len(valid),
            paired_actual_seeds=len(paired),paired_pre_success=sum(pre[k]['status']=='natural_success' for k in paired),
            paired_post_success=sum(post[k]['status']=='natural_success' for k in paired),
            infrastructure_skipped=sum(r['status']=='infrastructure_skipped' for r in rows)))
    assert len(tasks)==50
    save(B/'results/sft-evaluation-task-results.json',dict(time=time.time(),tasks=tasks,
         comparison='original versus visual-language SFT; 64 held-out requests per task, actual seeds paired; no recovery'))
    save(B/'visual-evaluation-complete.json',dict(time=time.time(),complete=True,tasks=50,
        episodes=len(post),result=str(B/'results/sft-evaluation-task-results.json')))
    save(B/'formal-complete.json',dict(time=time.time(),configs=['sidney_visual'],evaluation_complete=True))
    if read(B/'terminal-grpo-queue.json').get('after') != 'collection':
        runpy.run_path(str(B/'ops/terminal_grpo_queue_1204.py'))['activate']()

if __name__=='__main__':main()
