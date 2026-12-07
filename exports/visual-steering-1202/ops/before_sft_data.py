"""One queued data job: natural trials -> successful segments -> joint labels/data."""
import fcntl,json,os,subprocess,sys,time
from pathlib import Path

BASE=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
DATA=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
PYTHON='/home/chenyiteng/venvs/rlinf-7d07-openpi-robotwin/bin/python'
AGENT_PYTHON='/data/chenyiteng/projects/rpent_robotwin_lingbotvla/.venv-robotwin/bin/python'

def run_data_before_sft(status):
    plan=json.loads((BASE/'collection-queue.json').read_text())
    if not plan['enabled']:return
    output=Path(plan['output']);completion=output/'COLLECTION_COMPLETE.json'
    env={**os.environ,**json.loads((BASE/'inference-environment.json').read_text())}
    env['RPENT_VISUAL_STAGE_TOOLS']='1'
    while not completion.exists():
        while (BASE/'DATA_CREATION_PAUSED.json').is_file():
            time.sleep(15)
        status('VISUAL_DATA_NATURAL_COLLECTION',plan=str(BASE/'collection-queue.json'))
        sys.path.insert(0,str(Path.home()/'deployment-20261130/dojo-kit-reuse56'))
        from reuse_job import run_bound
        try:
            entry='parallel_natural_collection.py' if plan.get('shared_policy') else 'natural_failure_pipeline.py'
            run_bound([AGENT_PYTHON,'-uB',str(BASE/'inference'/entry),
                       '--plan',str(BASE/'collection-queue.json')],env,str(BASE/'rpent'),
                      BASE/f'natural-collection-{time.time_ns()}.log',54000)
        except (RuntimeError,subprocess.TimeoutExpired) as error:
            status('VISUAL_DATA_RETRY',stage='natural_collection',error=str(error)[-800:])
            time.sleep(30)
    assert completion.is_file()
    with (BASE/'visual-joint-data.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not (DATA/'joint/BUILD_COMPLETE.json').is_file():
            prepare_joint(status,plan,completion,env)


def prepare_joint(status,plan,completion,env):
    cpu={**env,'CUDA_VISIBLE_DEVICES':'','JAX_PLATFORMS':'cpu','OMP_NUM_THREADS':'4'}
    def call(command,name):
        status('VISUAL_DATA_PREPARATION',stage=name)
        with (BASE/(name+'.log')).open('a') as log:
            subprocess.run(command,cwd=BASE/'rpent',env=cpu,stdout=log,stderr=subprocess.STDOUT,check=True)
    def label(root,name):
        # The annotator skips finished episodes; retry only unresolved/API failures.
        while True:
            try:
                call([AGENT_PYTHON,'-uB',str(BASE/'data/robotwin50_annotate.py'),'--root',str(root),
                      '--source-cache',plan['source_cache'],'--workers','4'],name)
                return
            except subprocess.CalledProcessError as error:
                status('VISUAL_DATA_RETRY',stage=name,error=str(error));time.sleep(30)
    added=DATA/'collected'
    if not (added/'source_manifest.json').exists():
        call([PYTHON,'-uB',str(BASE/'data/prepare_collected_successes.py'),'--collection',str(completion),
              '--expert-manifest',str(DATA/'source_manifest.json'),'--output',str(added)],'prepare-collected-successes')
    manifest=json.loads((added/'source_manifest.json').read_text())
    extra=added/'joint'
    if manifest['sources'] and not (extra/'SAMPLE_COMPLETE.json').exists():
        cache=DATA/'collected-random-review-1206'
        cache.mkdir(exist_ok=True)
        with (cache/'ready-labels.lock').open('a') as early_labels:
            fcntl.flock(early_labels,fcntl.LOCK_EX)
            call([PYTHON,'-uB',str(BASE/'data/reuse_collected_reviews.py'),str(added),str(cache)],'reuse-collected-reviews')
        label(added,'label-collected-successes')
        entry="import sys,runpy;sys.path.append('/data/chenyiteng/projects/rpent_robotwin_lingbotvla/.venv-robotwin/lib/python3.11/site-packages');runpy.run_path("+repr(str(BASE/'data/review_destination_points.py'))+",run_name='__main__')"
        for attempt in range(2):
            try:
                call([PYTHON,'-uB','-c',entry,'--root',str(added),'--workers','8'],'review-collected-task-goals')
                break
            except subprocess.CalledProcessError:
                if attempt:raise
        call([PYTHON,'-uB',str(BASE/'data/robotwin50_pipeline.py'),'build','--manifest',str(added/'source_manifest.json'),
              '--annotations',str(added/'annotations'),'--output',str(extra),'--resume'],'build-collected-joint')
    expert=DATA/'expert-joint'
    if not (expert/'BUILD_COMPLETE.json').exists():
        label(DATA,'finish-expert-labels')
        while not (DATA/'QUALITY_REVIEW_COMPLETE.json').exists():
            status('VISUAL_DATA_QUALITY_REVIEW',root=str(DATA));time.sleep(30)
        while not (DATA/'TASK_GOAL_V4_COMPLETE.json').exists():
            status('VISUAL_DATA_TARGET_REVIEW',root=str(DATA),contract='task_goal_v4');time.sleep(30)
        call([PYTHON,'-uB',str(BASE/'data/robotwin50_pipeline.py'),'build','--manifest',str(DATA/'source_manifest.json'),
              '--annotations',str(DATA/'annotations'),'--output',str(expert),'--resume'],'build-expert-joint')
    command=[PYTHON,'-uB',str(BASE/'data/merge_joint_roots.py'),'--expert',str(expert),
             '--output',str(DATA/'joint'),'--collection',str(completion)]
    if manifest['sources']:command+=['--extra',str(extra)]
    call(command,'merge-one-joint')
