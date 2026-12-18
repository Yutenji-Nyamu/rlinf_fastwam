"""RoboDojo DE/DG. Replay score and episode-end on saved pose sequences only."""
import json, os, sys, time, hashlib, statistics
from pathlib import Path
from unittest.mock import patch
import numpy as np
import sim_dojo95 as d
import sim_bottle80 as base

def cached_step(manager, project, box, *args, **kwargs):
    # Installed once after layout reset, discarded with the manager. Read all moving bottles afresh.
    layout = manager.func_parser.layout_manager
    read_pose = layout.get_instance_pose
    fixed = {}
    def read(env_idx, inst_name):
        if inst_name != layout.get_instance_name(env_idx=env_idx, label='dustbin'):
            return read_pose(env_idx=env_idx, inst_name=inst_name)
        if env_idx not in fixed:
            fixed[env_idx] = read_pose(env_idx=env_idx, inst_name=inst_name)
        return fixed[env_idx]
    run = original(manager, project, box, *args, **kwargs)
    def step(*a, **kw):
        layout.get_instance_pose = read
        try:
            return run(*a, **kw)
        finally:
            layout.get_instance_pose = read_pose
    return step

original = base.short_step

def geometry_step(manager, project, box, *args, **kwargs):
    # Same code path and geometry threshold. Cache only dustbin geometry, per environment.
    import inspect
    src = inspect.getsource(original)
    assert src.count('results, poses = {}, {}') == src.count('poses[key] = item') == 1
    src = src.replace('    run = manager.step','    run = manager.step\n    bins = {}')
    src = src.replace('results, poses = {}, {}','results, poses = {}, bins.copy()')
    src = src.replace('poses[key] = item',"poses[key] = item\n                if label == 'dustbin':bins[key] = item")
    g = dict(vars(base))
    exec(compile(src,'<per-reset>','exec'),g)
    return g['short_step'](manager, project, box,*args, **kwargs)

def main(out, paired):
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and os.nice(0)==19
    s=d.s
    pools=s.runtime(Path.home()/'deployment-20261204/bottle-terminal-fp32-56',d.DR)
    d.setup()
    d.quat,=s.extract(d.DR/'utils/transformer.py',['cal_quat_dis'])
    root=out.parents[1]
    if paired:
        # Playback of one per card DE/DG wave on 50 score ticks per lane.
        groups={'DE':[],'DG':[]}
        for a,b in d.sample_batches(root,pools,d.DR):
            tag=a['route']
            if len(groups[tag])<4 and len(a['ids'])=={'DE':8,'DG':16}[tag]:
                groups[tag].append((d.load_layout(a,pools),a,[b[0]]*25+[b[1]]*25,None))
        assert [len(x)for x in groups.values()]==[4,4]
    else:
        groups={'DE':[],'DG':[],'late':[]}
        for a,b in d.sample_batches(root,pools,d.DR):
            groups[a['route']].append((d.load_layout(a,pools),a,b,None))
        links=iter(d.link_batches(root))
        for a,b in d.timelines(root,pools,d.DR):
            groups['late'].append((d.load_layout(a,pools),a,b,next(links)))
    results = {}
    for tag,batches in groups.items():
        active = 0
        for lm,a,seq,_ in batches:
            for x,_,idx in seq:
                for i in idx:
                    assert np.array_equal(a['x'][i,4],x[i,4])
                    active+=1
        funcs = {'prior':original,'pose':cached_step,'geometry':geometry_step}
        def sample(name,c=None):
            with patch.object(base,'short_step',funcs[name]):
                t = [d.replay(b,'jaws',c) for b in batches]
                return [z[0]for z in t],sum(z[1]for z in t)
        refs=[d.replay(b,'native')[0] for b in batches]
        calls={}; times={name:[] for name in funcs}
        for name in funcs:
            getter=d.Archive.get_state
            count=[0]
            def counted(m,is_relative):
                count[0]+=1
                return getter(m,is_relative)
            with patch.object(d.Archive,'get_state',counted):
                checked=sample(name)[0]
                assert checked==refs
            calls[name]=count[0]
        for rep in range(8):
            for name in (list(funcs) if rep%2==0 else list(funcs)[::-1]):
                checked,t=sample(name)
                assert checked==refs
                times[name].append(t)
        if tag=='late':
            for jaw in (0.,.79999,.8,.80001,1.):
                x=sample('prior',jaw)[0]
                for key in funcs: assert sample(key,jaw)[0]==x
        results[tag]=dict(active=active,ticks=sum(map(len,refs)),calls=calls,
             signature=hashlib.sha256(repr(refs).encode()).hexdigest(), seconds=times,
             median={k:statistics.median(v) for k,v in times.items()})
        print(tag,results[tag]['median'],calls,flush=True)
        (out/('batch.json' if paired else 'samples.json')).write_text(json.dumps(results,indent=2))

if __name__=='__main__':
    for paired in (True,False):
        main(Path(sys.argv[1]),paired)
