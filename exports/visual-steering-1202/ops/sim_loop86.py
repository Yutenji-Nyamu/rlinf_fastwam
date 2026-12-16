"""Isolated CPU driver for paired camera experiments on the RoboTwin drawer.

The controller sees only current qpos and component poses. Every variant starts
from a new CPU scene and receives the original episode's first 50 actions.
"""
from pathlib import Path
from multiprocessing.connection import Connection
from contextlib import contextmanager
import sys,os,time,multiprocessing as mp,subprocess,json,hashlib
import numpy as np

from sim_cpu79 import save

TASK='put_object_cabinet'
TAG='fixed73-task-50000'
SEEDS=(53,234,294,295,426,601,658,929,940,1118,1356,1497,1997)


def decode(folder):
    return [json.loads(l)for l in (folder/'chunks.jsonl').read_bytes().splitlines()]


def noise(seed,step):
    n=int.from_bytes(hashlib.sha256(f'{TASK}:{seed}:{step//50+1}'.encode()).digest()[:8],'big')
    return n%(2**63-1)


def reference(seed):
    from sim_screen81 import location
    return location(TAG)/f'seed-{seed}'


def episode(fd,seed,host,scope,path):
    with (path/f'worker-{seed}.log').open('wb')as f:
        os.dup2(f.fileno(),1)
        os.dup2(f.fileno(),2)
        from sim_cpu79 import attach
        from sim_scope79 import restore
        while True:
            case=fd.recv()
            if case is None:break
            ep=restore(seed)
            task=ep.task
            counts,_,_,trace=attach(task,'both',False)
            task.get_obs=lambda:{}
            step=0
            while True:
                done=bool(task.eval_success or step==700)
                obs=dict(won=bool(task.eval_success),done=done,step=step,seed=seed,
                         ticks=counts['ticks'],scores=counts['scores'],checks=trace.hexdigest())
                if not done:
                    task._update_render()
                    obs.update(body=scope.entity_poses(task.scene).copy(),eye=task.cameras.poses.copy(),
                        state=np.asarray(ep.env._robot_state(ep.sub)['qpos_target14'],dtype='f'),
                        digest=host.spec['digest'])
                fd.send(obs)
                if done:break
                cmds=fd.recv()
                assert cmds.shape==(50,14)and np.isfinite(cmds).all()
                for x in cmds:
                    task.take_action(x.astype(np.float64),action_type='qpos')
                    step+=1
                    assert task.take_action_cnt==step
                    if task.eval_success:break
                assert counts['ticks']==counts['scores']>0
            ep.env.offload(clear_cache=True)
        fd.close()


def cpu(path,control):
    from sim_scope79 import Frames,setup
    host=Frames()
    scope=setup(host)
    assert len(list(Path('/proc/self/task').iterdir()))==1
    ctx=mp.get_context('fork')
    workers={}
    success=False
    try:
        for seed in SEEDS:
            owner,child=ctx.Pipe()
            p=ctx.Process(target=episode,args=(child,seed,host,scope,path))
            p.start()
            child.close()
            workers[seed]=(owner,p)
        while True:
            batch=control.recv()
            if batch is None:break
            for k,v in batch.items():workers[k][0].send(v)
            obs={}
            for k in batch:
                owner,p=workers[k]
                assert owner.poll(120),(k,p.exitcode)
                obs[k]=owner.recv()
            control.send(obs)
        success=True
    finally:
        for fd,p in workers.values():
            if success:fd.send(None)
            elif p.is_alive():p.terminate()
        for fd,p in workers.values():
            p.join(30)
            fd.close()
            if success:assert p.exitcode==0
        control.close()


@contextmanager
def server(path):
    from sim_live79 import cpu_env,AP,B
    root=path/'cpu'
    root.mkdir()
    with (root/'driver.log').open('xb')as log:
        left,right=mp.Pipe()
        p=subprocess.Popen([AP,'-Bu',__file__,root,'worker',str(right.fileno())],cwd=B/'rpent',
            env=cpu_env(),stdout=log,stderr=subprocess.STDOUT,pass_fds=(right.fileno(),))
        right.close()
        def exchange(v):
            left.send(v)
            assert left.poll(180),p.poll()
            return left.recv()
        try:
            yield exchange
            left.send(None)
            assert p.wait(timeout=60)==0
        finally:
            left.close()
            if p.poll()is None:
                try:p.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    p.terminate()
                    p.wait(15)


def test(path):
    from sim_live79 import ROOT
    path.mkdir()
    code=lambda p:json.loads(p.read_bytes())
    originals={k:reference(k)for k in SEEDS}
    chunks={k:decode(p)for k,p in originals.items()}
    source=code(ROOT/'survey79/53/events.json')['digest']
    seen={}
    for k,row in chunks.items():
        for v in row:assert v['noise_seed']==noise(k,v['start'])
    current=time.monotonic()
    with server(path)as send:
        for run in range(2):
            since=time.monotonic()
            rows=send({s:'reset'for s in SEEDS})
            warm=time.monotonic()
            marks={}
            end={}
            while rows:
                commands={}
                for k,r in rows.items():
                    step=r['step']
                    if r['done']:
                        assert r['won']==code(originals[k]/'result.json')['native_success']and step==chunks[k][-1]['end']
                        assert r['scores']==r['ticks']
                        end[str(k)]=r
                        continue
                    assert r['digest']==source
                    marks.setdefault(k,[]).append(r)
                    with np.load(originals[k]/f'input-{step:04d}.npz')as f:
                        assert np.array_equal(r['state'],f['state']),(step,k,r['state'],f['state'])
                        commands[k]=f['actions']
                rows=send(commands)if commands else {}
            print(run,'won',sum(x['won']for x in end.values()),'frames',sum(map(len,marks.values())),flush=True)
            if run:assert end==seen[0]['end']
            for k,v in marks.items():
                q=path/f'{k}.npz'
                data={name:np.stack([x[name]for x in v])for name in ('body','eye','state','step')}
                if not run:np.savez(q,**data)
                else:
                    with np.load(q)as old:
                        for name,arr in data.items():assert np.array_equal(arr,old[name]),(name,k)
            seen[run]=dict(end=end,setup_s=warm-since,rollout_s=time.monotonic()-warm)
            save(path/'report.json',seen)
    print('ok',round(time.monotonic()-current,3),flush=True)


if __name__=='__main__':
    if len(sys.argv)>2 and sys.argv[2]=='worker':cpu(Path(sys.argv[1]),Connection(int(sys.argv[3])))
    else:test(Path(sys.argv[1]))
