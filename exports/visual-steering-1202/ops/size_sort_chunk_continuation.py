"""Finish true chunk-end evaluations only when a recorded native success was missed at the last available boundary."""
import hashlib
import sys
import subprocess
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from size_sort_score_frequency import ROOT,SOURCE,BANK
from size_runtime import B,AP,environment,setting
from size_official_cohort import read,save

def worker(port,seeds):
    import numpy as np
    from size_eval_episode import Episode,attach_guidance,policy_input,points
    from size_sorted_score import scalar_success
    from size_cpu_planner import attach
    from size_solver_cache import enable_if_verified
    enable_if_verified(B/'size-ranking-1207/solver-cache-verified.json')
    args=SimpleNamespace(output=ROOT/'continuation',condition='A',instruction_manifest=BANK,policy_endpoint=f'http://127.0.0.1:{port}',
                         screened_reset=True,checkpoint=read(SOURCE/f'seed-{seeds[0]}/initial.json')['checkpoint'])
    episodes=[Episode(args,s) for s in seeds];pool=attach(episodes,3)
    def one(ep):
        ep.task.check_success=lambda:False
        source=SOURCE/f'seed-{ep.seed}';files=sorted(source.glob('input-*.npz'));step=0;called=0;state_hash=hashlib.sha256()
        while step<ep.limit:
            obs,_=ep.observe()
            if called<len(files):
                with np.load(files[called]) as inp:actions=inp['actions']
            else:
                packed=policy_input(attach_guidance(obs,instruction=None,guidance=None))
                call=called+1;noise=int.from_bytes(hashlib.sha256(f'{ep.task_name}:{ep.seed}:{call}'.encode()).digest()[:8],'big')%(2**63-1)
                req=dict(task=ep.task_name,seed=ep.seed,call=call,noise_seed=noise);packed['_collection_request']=req
                result=ep.policy.predict(packed);actions=np.asarray(result['action'])
                if result['request']!=req or actions.shape!=(50,14) or not np.isfinite(actions).all():raise ValueError('Invalid continuation')
            called+=1
            for a in actions:ep.task.take_action(a.astype(np.float64),action_type='qpos');step+=1
            if called<=len(files):
                s=ep.env._robot_state(ep.sub)
                for x in (s['qpos_target14'],points(ep.task)):state_hash.update(np.asarray(x).tobytes())
            if scalar_success(ep.task):
                if called<=len(files):raise ValueError('Stored boundary disagrees')
                break
        old=read(ROOT/'continuation-targets.json')[str(ep.seed)]
        if state_hash.hexdigest()!=old['states']:raise ValueError('State mismatch at original boundary')
        return dict(seed=ep.seed,native_success_step=old['native_steps'],chunk_success=bool(scalar_success(ep.task)),
                    chunk_terminal_step=step,new_policy_calls=called-len(files))
    with ThreadPoolExecutor(len(episodes)) as ex:rows=list(ex.map(one,episodes))
    pool.shutdown()
    for ep in episodes:ep.env.offload(clear_cache=True)
    save(ROOT/'continuation-results.json',rows)
def run():
    from size_experiment_queue import start_service,wait_services
    from size_sort_score_frequency import finish_boundary_sample
    finish_boundary_sample()
    path=B/'public/size-sort-score-frequency.json';r=read(path)
    misses={str(x['seed']):x for wave in r['waves'] for x in wave['rows'] if x['native_success'] and x['endpoint']['50'] is None}
    if not misses:
        r['closed_loop_continuations']=[];save(path,r);return
    save(ROOT/'continuation-targets.json',misses)
    card=5;port=63651;ck=read(SOURCE/'seed-0/initial.json')['checkpoint']
    with ExitStack() as stack:
        svc=start_service(stack,[sys.executable,str(B/'ops/size_runtime.py'),str(card),'policy','--model-path',ck,'--rlinf-repo',setting('--pi05-rlinf-repo'),
                          '--port',str(port),'--max-batch','48','--metrics',str(ROOT/'continuation-batches.jsonl')],port,ROOT/'continuation-policy.log')
        wait_services([svc])
        with (ROOT/'continuation-worker.log').open('wb') as log:
            subprocess.run([AP,'-Bu',__file__,'worker',str(port),*misses],env=environment(card),cwd=B/'rpent',stdout=log,stderr=subprocess.STDOUT,check=True)
    r['closed_loop_continuations']=read(ROOT/'continuation-results.json');save(path,r)
if __name__=='__main__':
    if len(sys.argv)>1:worker(int(sys.argv[2]),list(map(int,sys.argv[3:])))
    else:run()
