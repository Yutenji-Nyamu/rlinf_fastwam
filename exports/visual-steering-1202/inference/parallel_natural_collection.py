"""Collect one task's 64 trials at a time using two resident batched policies.

The accepted one-episode collector, resident agent monitor, success check and
recovery teacher are reused. Successes are retained; real failures can be
recovered after each task, without waiting for all 50 tasks to finish.
"""
from __future__ import annotations
import argparse,csv,json,os,socket,subprocess,sys,threading,time
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from natural_failure_pipeline import read,write

BASE=Path(__file__).resolve().parents[1]


def free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));return sock.getsockname()[1]


def gpu_rows():
    output=subprocess.check_output(['nvidia-smi','-i','5,6',
        '--query-gpu=index,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    return {int(r[0]):dict(used_mib=float(r[1]),total_mib=float(r[2]),utilization=float(r[3]))
            for r in csv.reader(output.splitlines())}


def main():
    from rpent.utils.rpc.http_rpc import HttpRpcClient
    parser=argparse.ArgumentParser();parser.add_argument('--plan',type=Path,required=True)
    a=parser.parse_args();plan=read(a.plan);assert plan['physical_gpus']==[5,6]
    root=Path(plan['output']);root.mkdir(parents=True,exist_ok=True)
    runtime=root/'parallel-runtime';runtime.mkdir(exist_ok=True)
    if (root/'COLLECTION_COMPLETE.json').is_file():return 0
    template=read(BASE/'inference/agent_monitor_smoke_argv.json')
    arg=lambda key:template[template.index(key)+1]
    env={**os.environ,**read(BASE/'inference-environment.json'),'RPENT_VISUAL_STAGE_TOOLS':'1',
         'RPENT_SHARED_POLICY':'1','RPENT_CAPTURE_TIMING':'1','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','PYTHONPATH':str(BASE/'rpent')}
    env.update(RPENT_CAPTURE_CAMERAS=plan.get('capture_cameras','policy3'),
               RPENT_RAY_SPP=str(plan.get('ray_spp',32)))
    benchmark=read(Path(plan['policy_benchmark']))
    batch=max(8,min(64,int(benchmark['selected_inference_batch'])))
    services={};streams=[];gpu_log=[];stop=threading.Event()
    def monitor():
        with (runtime/'gpu.jsonl').open('a') as log:
            while not stop.is_set():
                row=dict(time=time.time(),gpus=gpu_rows());gpu_log.append(row)
                log.write(json.dumps(row)+'\n');log.flush();stop.wait(1)
    def trial_once(item,gpu,recover=False):
        run=root/item['task']/f"seed-{item['seed']}";run.mkdir(parents=True,exist_ok=True)
        if (run/'done.json').exists():
            prior=read(run/'done.json')
            if prior['status'] in ('natural_success','recovered','infrastructure_skipped'):
                return prior
            if prior['status']=='natural_failure' and not recover:return prior
            if (prior['status']=='natural_failure' and not prior.get('recovery_deferred') and
                (not prior.get('failure',{}).get('recoverable') or
                 prior.get('recovery_attempt_budget',0)>=plan['recovery_attempts'])):
                return prior
        one=run/('recovery-plan.json' if recover else 'natural-plan.json')
        local={**plan,'partial':True,'episodes':[item],'execution_gpu':gpu,
               'policy_endpoint':services[gpu]['endpoint'],'defer_recovery':not recover,
               'progress_path':str(run/('recovery-progress.json' if recover else 'natural-progress.json'))}
        write(one,local)
        with (run/('recovery-pipeline.log' if recover else 'natural-pipeline.log')).open('a') as log:
            result=subprocess.run([sys.executable,'-uB',str(BASE/'inference/natural_failure_pipeline.py'),
                                   '--plan',str(one)],cwd=BASE/'rpent',
                                  env={**env,'CUDA_VISIBLE_DEVICES':str(gpu)},stdout=log,stderr=subprocess.STDOUT)
        if (run/'done.json').exists():return read(run/'done.json')
        if (run/'initialization_rejected.json').exists():return read(run/'initialization_rejected.json')
        return dict(task=item['task'],seed=item['seed'],status='collection_error',returncode=result.returncode)
    def trial(item,gpu,recover=False):
        # Keep each trial in its own modulo-64 seed stream. This only handles
        # native reset rejection; never select seeds using policy/expert success.
        infrastructure_retries=0
        for _ in range(32):
            row=trial_once(item,gpu,recover)
            if row['status']=='collection_error':
                if infrastructure_retries<1:
                    infrastructure_retries+=1;continue
                row.update(status='infrastructure_skipped',reason='episode-local collection error after one retry',time=time.time())
                write(root/item['task']/f"seed-{item['seed']}"/'done.json',row)
                return row
            if row['status']!='initialization_rejected':return row
            item.setdefault('initialization_rejections',[]).append(dict(seed=item['seed'],reason=row['reason']))
            item['seed']+=plan['episodes_per_task']
        return dict(task=item['task'],seed=item['seed'],status='collection_error',error='32 native resets rejected')
    def wave(items,width,recover=False):
        rows=[];started=time.time()
        with ThreadPoolExecutor(max_workers=width) as left,ThreadPoolExecutor(max_workers=width) as right:
            pending={(left if i%2==0 else right).submit(trial,item,5+i%2,recover):item for i,item in enumerate(items)}
            for future in as_completed(pending):
                item=pending[future]
                try:row=future.result()
                except Exception as error:row=dict(task=item['task'],seed=item['seed'],status='collection_error',error=str(error))
                rows.append(row)
                print(json.dumps(dict(event='episode',**row)),flush=True)
        result=dict(time=time.time(),seconds=time.time()-started,envs_per_gpu=width,recovery=recover,
                    attempts=len(rows),successes=sum(r['status'] in ('natural_success','recovered') for r in rows))
        with (runtime/'waves.jsonl').open('a') as log:log.write(json.dumps(result)+'\n')
        write(a.plan,plan)
        return rows
    try:
        for gpu in (5,6):
            port=free_port();endpoint=f'http://127.0.0.1:{port}'
            log=(runtime/f'policy-g{gpu}.log').open('a');streams.append(log)
            command=[arg('--pi05-python'),'-uB',str(BASE/'inference/batched_pi05.py'),
                '--model-path',plan.get('model_path',arg('--vla-model-path')),
                '--rlinf-repo',plan.get('policy_rlinf_repo',arg('--pi05-rlinf-repo')),
                '--port',str(port),'--max-batch',str(batch),'--wait-ms','20',
                '--metrics',str(runtime/f'policy-g{gpu}-batches.jsonl')]
            child=subprocess.Popen(command,cwd=BASE/'rpent',env={**env,'CUDA_VISIBLE_DEVICES':str(gpu)},
                                   stdout=log,stderr=subprocess.STDOUT)
            services[gpu]=dict(process=child,endpoint=endpoint)
            client=HttpRpcClient(endpoint);deadline=time.monotonic()+300
            while True:
                if child.poll() is not None:raise RuntimeError(f'Policy GPU{gpu} exited: {child.returncode}')
                try:
                    if client.call('healthz',timeout_s=2)['status']=='ok':break
                except Exception:
                    if time.monotonic()>deadline:raise
                    time.sleep(1)
        baseline=gpu_rows();threading.Thread(target=monitor,daemon=True).start()
        by_task={}
        for item in plan['episodes']:by_task.setdefault(item['task'],[]).append(item)
        width=plan.get('envs_per_gpu')
        records=[]
        for task,items in by_task.items():
            if width is None:
                # These are ordinary retained dataset trials, also measuring the
                # renderer's footprint alongside the resident policies.
                stamp=time.time();records+=wave(items[:8],4)
                measured=[r for r in gpu_log if r['time']>=stamp]
                peak={g:max((r['gpus'][g]['used_mib'] for r in measured),default=baseline[g]['used_mib']) for g in (5,6)}
                per_env={g:max(128,(peak[g]-baseline[g]['used_mib'])/4) for g in (5,6)}
                capacities={g:int((baseline[g]['total_mib']*.90-baseline[g]['used_mib'])/per_env[g]) for g in (5,6)}
                width=max(4,max((n for n in (4,8,16,32) if n<=min(capacities.values())),default=4))
                plan['envs_per_gpu']=width;plan['policy_batch']=batch;write(a.plan,plan)
                write(runtime/'parallelism.json',dict(envs_per_gpu=width,policy_batch=batch,
                    baseline=baseline,measured_peak=peak,per_env_estimate=per_env,capacity_estimate=capacities,
                    source='8 real retained trials; 10 percent memory margin; cap at 32 environments per GPU'))
                items=items[8:]
            if items:
                task_records=wave(items,width)
                if plan.get('recover_after_each_task',False):
                    failed={(r['task'],r['seed']) for r in task_records if r['status']=='natural_failure' and r.get('recovery_deferred')}
                    recovery_items=[i for i in items if (i['task'],i['seed']) in failed]
                    if recovery_items:
                        recovery_width=min(width,plan.get('recovery_envs_per_gpu',width))
                        recovered={(r['task'],r['seed']):r for r in wave(recovery_items,recovery_width,recover=True)}
                        task_records=[recovered.get((r['task'],r['seed']),r) for r in task_records]
                records+=task_records
            write(root/'progress.json',dict(time=time.time(),complete=False,phase='natural',episodes=records))
        # Reuse already retained natural successes; only real failures enter this phase.
        lookup={(r['task'],r['seed']):r for r in records}
        failures=[item for item in plan['episodes'] if lookup[(item['task'],item['seed'])].get('status')=='natural_failure' and lookup[(item['task'],item['seed'])].get('recovery_deferred')]
        if failures:
            recovery_width=min(width,plan.get('recovery_envs_per_gpu',width))
            for row in wave(failures,recovery_width,recover=True):lookup[(row['task'],row['seed'])]=row
        records=[lookup[(item['task'],item['seed'])] for item in plan['episodes']]
        complete=all(r['status'] in ('natural_success','natural_failure','recovered','infrastructure_skipped') and
                     not r.get('recovery_deferred') for r in records)
        write(root/('COLLECTION_COMPLETE.json' if complete else 'progress.json'),
              dict(time=time.time(),complete=complete,episodes=records))
        return 0 if complete else 1
    finally:
        stop.set()
        for service in services.values():
            try:HttpRpcClient(service['endpoint']).call('shutdown',timeout_s=5)
            except Exception:pass
            child=service['process']
            try:child.wait(timeout=20)
            except subprocess.TimeoutExpired:child.terminate();child.wait(timeout=20)
        for stream in streams:stream.close()


if __name__=='__main__':raise SystemExit(main())
