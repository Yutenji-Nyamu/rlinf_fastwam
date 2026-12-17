"""Opt-in drawer camera reuse. All episodes execute native physics and fresh policy requests.
The default command previews only. Only the offline smoke test uses archived commands.
"""
import argparse
import json
import os
import resource
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

from sim_live79 import B, BANK, EVALUATION, ROOT, AP, JOBS, OPS, q, child, compare, gpu_env, cpu_env

REFERENCE = 'cabinet-placement75-route-only-44500'
SAMPLE = 'cabinet-placement75-final-25000'
PANEL = B/'public'/f'{BANK[1:]}.json'
NAMES = ('head_camera','left_camera','right_camera')


def bank(tag):
    label = tag if tag.startswith('cabinet-') else 'cabinet-'+tag
    return EVALUATION/(label+BANK)/'formal/A'


class History:
    """Per-episode, irrevocably fall back on the first different request or state."""
    camera_names = NAMES

    def __init__(self, scope, address, seed):
        import numpy as np
        from cabinet_release75 import action_plan
        self.scope, self.address = scope, address
        self.old = bank(REFERENCE)/f'seed-{seed}'
        bundle = ROOT/'survey79'/str(seed)
        self.digest = q.read(bundle/'events.json')['digest']
        self.meta = q.read(self.old/'initial.json')
        self.commands = action_plan(self.old)
        with np.load(self.old/'scorer.npz') as data:
            self.trace = data['step_xyz_tcp_grip_qpos']
        with np.load(bundle/'frames.npz') as frames:
            self.frames = list(zip(frames['steps'], frames['bodies'], frames['cameras'], strict=True))
        assert len(self.commands) == len(self.trace)
        self.match = True
        self.accessed = self.cached = self.draws = self.warm = 0
        self.prior = []
        self.remote = self.ep = None
        self.final_hit = False

    def reset(self, spec):
        self.spec = spec
        self.match = spec['digest'] == self.digest

    def bind(self, ep):
        import numpy as np
        from PIL import Image
        self.ep = ep
        info = q.read(ep.out/'initial.json')
        assert all(self.meta[k] == info[k] for k in
                   ('seed','task','camera','initial_qpos','tcp','xyz','horizon','limit','condition'))
        take, observe = ep.task.take_action, ep.observe

        # Native take_action requests a screenshot on success before Episode
        # increments its counter. In this A-only path it is read only by the
        # disabled video recorder. Episode.observe immediately saves final.png.
        get_obs = ep.task.get_obs
        assert ep.task.eval_video_path is None
        def on_success(*args, **kwargs):
            if ep.task.eval_success and ep.task.take_action_cnt > ep.step:
                return None
            return get_obs(*args, **kwargs)
        ep.task.get_obs = on_success

        def action(cmd, *args, **kwargs):
            j = ep.step
            if self.match:
                self.match = j < len(self.commands) and np.array_equal(cmd, self.commands[j])
            return take(cmd, *args, **kwargs)

        def observation(depth=False):
            t = ep.step
            if self.match and t:
                self.match = np.array_equal(ep.geometry, self.trace[:t])
            if ep.task.eval_success or t >= ep.limit:
                # The only consumer here is the terminal head PNG. No wrist is synthesized.
                if self.match and t == len(self.trace) and self.cached == len(self.frames):
                    self.final_hit = True
                    with Image.open(self.old/'final.png') as img:
                        return {'views':{'head':{'rgb':np.array(img.convert('RGB'))}}}, None
                self.match = False
            return observe(depth)

        ep.task.take_action, ep.observe = action, observation

    def render(self, bodies, poses):
        import numpy as np
        i = self.accessed
        self.accessed += 1
        step = 0 if self.ep is None else self.ep.step
        if self.match and i < len(self.frames):
            mark, b, c = self.frames[i]
            if mark == step and np.array_equal(b, bodies) and np.array_equal(c, poses):
                with np.load(self.old/f'input-{step:04d}.npz') as f:
                    if step:
                        state = self.ep.env._robot_state(self.ep.sub)['qpos_target14']
                    else:
                        state = self.meta['initial_qpos']
                    if np.array_equal(np.asarray(state,dtype='f'), f['state']):
                        rgb = dict(zip(NAMES, (f['head'], *f['wrists']), strict=True))
                        m = self.meta['camera']
                        self.prior.append((bodies.copy(), poses.copy()))
                        self.cached += 1
                        return rgb, dict(head_camera=dict(intrinsic_cv=m['intrinsic_K'],
                            extrinsic_cv=m['extrinsic_cv'],cam2world_gl=m['cam2world_gl']),
                            left_camera={},right_camera={})
        self.match = False
        if self.remote is None:
            assert self.address != 'smoke', (self.old.name, step, i, 'unexpected miss')
            self.remote = self.scope.RenderClient(self.address)
            self.remote.reset(self.spec)
            assert set(self.remote.camera_names) == set(NAMES)
            self.order = [NAMES.index(n) for n in self.remote.camera_names]
            for b, c in self.prior:
                self.remote.render(b, c[self.order])
                self.warm += 1
            self.prior.clear()
        self.draws += 1
        return self.remote.render(bodies, poses[self.order])

    def close(self):
        if self.remote is not None:
            self.remote.close()
            self.remote = None


def worker(idx, d, scope, tag, address, endpoint, seeds):
    from sim_fan79 import Client, Archive, attach, save
    with (d/f'cpu-{idx}.log').open('xb') as log:
        os.dup2(log.fileno(),1)
        os.dup2(log.fileno(),2)
        import size_eval_episode as runner
        args = SimpleNamespace(output=d, condition='A', seeds=seeds, screened_reset=True,
            production_sorting=False, checkpoint=str(JOBS/tag), instruction_manifest=PANEL,
            policy_endpoint=endpoint, sam_endpoint=None, refine=False, collect_action_images=False)
        for seed in seeds:
            start = time.monotonic()
            history = History(scope, address, seed)
            scope._client = Client(history)
            if address == 'smoke':
                tape = Archive(history.old)
                runner.Pi05VLAClient = lambda transport: tape
            try:
                ep = runner.Episode(args, seed)
                history.bind(ep)
                counts, _, _, _ = attach(ep.task, 'paired', False)
                ready = time.monotonic()
                ep.run()
                end = time.monotonic()
                assert counts['scores'] == counts['ticks'] > 0
                assert history.accessed + int(history.final_hit) == ep.calls + 1
                rec = dict(seed=seed, start=start, ready=ready, end=end, clocks=scope._client.seconds,
                    hits=history.cached, warm=history.warm, final_hit=history.final_hit,
                    draws=history.draws, ticks=counts['ticks'], won=bool(ep.task.eval_success),
                    skipped=scope._client.skipped, steps=ep.step, calls=ep.calls)
                save(ep.out/'performance.json',rec)
                ep.env.offload(clear_cache=True)
                del ep
            finally:
                scope.close_worker_client()


def audit(folder, tag, seeds):
    import numpy as np
    from PIL import Image
    base = bank(tag)
    rows = compare(folder, base, seeds)
    for row in rows:
        a,b = (p/f"seed-{row['seed']}" for p in (folder,base))
        names = lambda d: {f.name for f in d.glob('veto-*.npy')}
        row['same_veto'] = names(a)==names(b) and all(np.array_equal(np.load(a/n),np.load(b/n)) for n in names(a))
        with Image.open(a/'final.png') as x, Image.open(b/'final.png') as y:
            row['same_final'] = np.array_equal(np.array(x),np.array(y))
        row['ok'] = (row['same_chunks'] and row['same_states'] and row['shots']==row['identical']==3*row['calls']
                     and row['actions']==row['calls'] and row['won']==row['ref_won'] and row['same_veto'] and row['same_final'])
    q.save(folder/'compare.json',rows)
    return [r['seed'] for r in rows if not r['ok']]


def run_live(root, tag, card, lanes, seeds):
    root.mkdir(parents=True,exist_ok=False)
    port = 53840+card
    t0 = time.monotonic()
    soft,hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE,(min(max(soft,8192),hard),hard))
    with ExitStack() as stack:
        import tempfile
        addr = str(Path(stack.enter_context(tempfile.TemporaryDirectory(prefix='robo104-')))/'r')
        gpu = gpu_env(card)
        server = child(stack,[AP,'-Bu',OPS/'sim_live79.py','render',addr,str(os.getpid())],
                       root/'render.log',gpu)
        svc = q.start_service(stack,[sys.executable,str(OPS/'cabinet_policy73.py'),str(card),'policy','normal',
            '--model-path',str(JOBS/tag),'--rlinf-repo',__import__('size_runtime').setting('--pi05-rlinf-repo'),
            '--port',str(port),'--max-batch','16','--metrics',str(root/'batches.jsonl')],port,root/'policy.log')
        q.wait_services([svc])
        ready = time.monotonic()
        while not Path(addr).exists():
            if server.poll() is not None or time.monotonic()-ready>120:
                raise RuntimeError('RoboScope service unavailable')
            time.sleep(.15)
        proc = child(stack,[AP,'-Bu',Path(__file__).resolve(),'--worker',addr,str(root/'episodes'),tag,
                      f'http://127.0.0.1:{port}',str(lanes),*map(str,seeds)],root/'worker.log',cpu_env())
        if proc.wait()!=0 or server.poll() is not None:
            raise RuntimeError('See worker and per-process logs')
        ended = time.monotonic()
    done = time.monotonic()
    folder = root/'episodes'
    per = [q.read(folder/f'seed-{s}/performance.json') for s in seeds]
    reqs = [r for line in (root/'batches.jsonl').read_bytes().splitlines() for r in json.loads(line)['requests']]
    assert {r['numerical_width'] for r in reqs}=={16}
    result = dict(target=tag, reference=REFERENCE, card=card, lanes=lanes, count=len(seeds),
        successes=sum(r['won'] for r in per), steps=sum(r['steps'] for r in per),
        ticks=sum(r['ticks'] for r in per), calls=sum(r['calls'] for r in per), requests=len(reqs),
        hits=sum(r['hits'] for r in per), final_hits=sum(r['final_hit'] for r in per),
        draws=sum(r['draws'] for r in per), history=sum(r['warm'] for r in per),
        scenes=[r['seed'] for r in per if r['draws']], load_s=ready-t0, run_s=ended-ready,
        wall_s=done-t0, width=16)
    q.save(root/'online.json',result)
    print(result,flush=True)


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    if sys.argv[1:2] == ['--worker']:
        import sim_fan79
        address, output, tag, endpoint, lanes, *seeds = sys.argv[2:]
        sim_fan79.worker = worker
        sim_fan79.run(Path(output), tag, address, endpoint, list(map(int,seeds)), int(lanes))
        return
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target',default=SAMPLE)
    p.add_argument('--card',type=int,choices=(5,6),default=6)
    p.add_argument('--lanes',type=int,choices=range(1,49),default=24)
    p.add_argument('--audit',type=Path)
    p.add_argument('--confirmed',action='store_true')
    args = p.parse_args()
    tag = args.target
    assert Path(tag).name == tag and tag.startswith(('cabinet-','fixed73-'))
    assert q.read(JOBS/tag/'size_slots.json')['scheduler'] in ('cabinet-placement75','cabinet-regrasp-v1',
           'cabinet-recenter-v1','cabinet-joint93','cabinet-prevent75')
    seeds = q.read(PANEL)['seeds']
    assert len(seeds)==len(set(seeds))==192
    if args.audit:
        assert ROOT in args.audit.resolve().parents
        res = q.read(args.audit/'online.json')
        fail = audit(args.audit/'episodes',res['target'],seeds)
        print('different',len(fail),fail,flush=True)
        if fail:
            raise RuntimeError('Full native run differs')
        return
    assert all((ROOT/'survey79'/str(k)/'frames.npz').is_file() and
               (bank(REFERENCE)/f'seed-{k}/scorer.npz').is_file() for k in seeds)
    print('Recompute all 192 episodes, reuse only matching raw camera observations.',REFERENCE,tag,flush=True)
    if args.confirmed:
        run_live(ROOT/f'cam104-{time.time_ns()}',tag,args.card,args.lanes,seeds)


if __name__ == '__main__':
    main()
