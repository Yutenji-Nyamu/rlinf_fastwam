"""Two TG waves with a new scene per worker, using the recorded native camera responses."""
import gc, json, os, sys, time, multiprocessing as mp
from pathlib import Path
import sim_tg79 as tg
from sim_cpu79 import save

def replay_ticks(folder, *args):
    # Differential trace at every original score check. No extra physics or render.
    from hashlib import sha256
    from cabinet_slots import handle_position
    import sim_trial_twin
    orig = sim_trial_twin.instrument
    digest = sha256()
    n = 0
    def trace(task, *params):
        result = orig(task, *params)
        check = task.check_success
        def observed():
            nonlocal n
            ok = check()
            pose = task.object.get_pose()
            for arm in (task.robot.left_entity, task.robot.right_entity):
                tg.signature(digest, arm.get_qpos())
                tg.signature(digest, arm.get_qvel())
            for value in (pose.p, pose.q, handle_position(task), [int(ok)]):
                tg.signature(digest, value)
            n += 1
            return ok
        task.check_success = observed
        return result
    sim_trial_twin.instrument = trace
    try:
        tg.run_one(folder, *args)
    finally:
        sim_trial_twin.instrument = orig
    assert n == 500, n
    (folder/'ticks.sha256').write_text(digest.hexdigest())

def worker(i, box, render, waves):
    with (box/f'log-{i}').open('wb') as f:
        os.dup2(f.fileno(),1)
        os.dup2(f.fileno(),2)
        for wave in waves:
            folder=box/str(wave)/str(i)
            start=time.monotonic()
            replay_ticks(folder,box.parents[2],render,'archive',(i//8+wave)%4,i%8,False)
            gc.collect()
            rec=json.loads((folder/'step.json').read_bytes())
            assert not rec['diff'],(wave,i,rec['diff'])
            assert rec['check']==rec['physics_ticks'] and rec['steps']==50
            save(folder/'span.json', dict(start=start,finished=time.monotonic()))
            tg.barrier.wait(timeout=240)

def main(box):
    box.mkdir()
    render=tg.setup(None)
    tg.install(render)
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert len(list(Path('/proc/self/task').iterdir()))==1
    ctx=mp.get_context('fork')
    tg.barrier=ctx.Barrier(96)
    def batch(name,waves):
        folder=box/name
        folder.mkdir()
        for wave in waves:(folder/str(wave)).mkdir()
        procs=[ctx.Process(target=worker,args=(i,folder,render,waves))for i in range(96)]
        start=time.monotonic()
        for p in procs:p.start()
        for p in procs:p.join()
        dur=time.monotonic()-start
        bad=[i for i,p in enumerate(procs) if p.exitcode]
        assert not bad,bad
        out=[]
        for w in waves:
            points=[folder/str(w)/str(i)for i in range(96)]
            rows=[json.loads((p/'step.json').read_bytes())for p in points]
            spans=[json.loads((p/'span.json').read_bytes())for p in points]
            out.append(dict(wave=w,build=max(r['ready']for r in rows)-min(r['start']for r in spans),
                execute=max(r['end']for r in rows)-min(r['ready']for r in rows),
                wall=max(r['finished']for r in spans)-min(r['start']for r in spans),
                ticks=sum(r['check']for r in rows), actions=sum(r['steps']for r in rows)))
        result=dict(seconds=dur,waves=out)
        print(name,result)
        save(folder/'result.json',result)
        return result
    a=batch('cold0',[0])
    b=batch('warm',[0,1])
    c=batch('cold1',[1])
    matched = 0
    for i in range(96):
        for w in (0,1):
            p = Path(str(w))/str(i)/'ticks.sha256'
            assert (box/f'cold{w}'/p).read_bytes()==(box/'warm'/p).read_bytes()
            matched += 500
    save(box/'result.json',dict(cold=[a,c],warm=b,matched_ticks=matched,
        saved_fraction=1-b['seconds']/(a['seconds']+c['seconds'])))

if __name__=='__main__':main(Path(sys.argv[1]))
