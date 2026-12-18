"""Compare exact reuse of unchanged bottle tests on real saved Dojo snapshots.
Usage: python -B sim_score108.py SIM_ARCHIVE. CPU only, no Kit or GPU."""
import hashlib
import inspect
import json
import os
from pathlib import Path
from statistics import median
import sys
from unittest.mock import patch

import numpy as np
import sim_score106 as old
from sim_score106 import d, base

counts = [0, 0, 0]


def exact_test(manager, project, box, *args, coarse=False, **kwargs):
    # Build the previous and new versions from the same archived implementation.
    # The fixed bucket geometry and the last result are both scoped to a reset.
    src = inspect.getsource(old.original)
    assert src.count('results, poses = {}, {}') == src.count('poses[key] = item') == 1
    src = src.replace('    run = manager.step', '    run = manager.step\n    bins, last, radius = {}, {}, {}')
    src = src.replace('results, poses = {}, {}', 'results, poses = {}, bins.copy()')
    src = src.replace('poses[key] = item', "poses[key] = item\n                if label == 'dustbin':bins[key] = item")
    # Only the immutable result of one predicate is reused. Read the pose on every tick.
    before = '        def shape(env, label):'
    src = src.replace(before, '        def shape(env, label, readings=None):')
    src = src.replace('pos, rot = layout.get_instance_pose(env_idx=env, inst_name=name)',
                      'pos, rot = readings if readings is not None else layout.get_instance_pose(env_idx=env, inst_name=name)')
    anchor = '            a = shape(e, q["label_A"])'
    assert src.count(anchor) == 1
    src = src.replace(anchor, '''            name = layout.get_instance_name(env_idx=e, label=q['label_A'])
            if name is None:
                return before(q)
            pair = layout.get_instance_pose(env_idx=e, inst_name=name)
            if pair[0] is None or pair[1] is None:
                return before(q)
            if coarse:
                # One vertex of the bottle must be inside the bin's xy bounds.
                # Its distance from the body origin never exceeds the precomputed radius.
                bucket = shape(e, q['label_B'])
                if bucket is not None and bucket[2] is not None:
                    lower, upper = bucket[2]
                    if key not in radius:
                        vertices = box_reader(env_idx=e, inst_name=name)
                        if vertices is None:
                            return before(q)
                        radius[key] = min(np.linalg.norm(np.asarray(vertices,dtype=float),axis=1))+1.e-8
                    r = radius[key]
                    x,y = pair[0][:2]
                    if x < lower[0]-r or x > upper[0]+r or y < lower[1]-r or y > upper[1]+r:
                        counts[2] += 1
                        results[key] = float(0)
                        return 0.
            stamp = tuple(np.asarray(x, dtype=float).tobytes() for x in pair)
            counts[0] += 1
            if key in last and last[key][0] == stamp:
                counts[1] += 1
                results[key] = last[key][1]
                return results[key]
            a = shape(e, q['label_A'], pair)''')
    src = src.replace('                    results[key] = 0.', '                    last[key] = (stamp, 0.)\n                    results[key] = 0.')
    src = src.replace('            return results[key]\n\n        parser.is_A_on_B_bottom = test',
                      '            last[key] = (stamp, results[key])\n            return results[key]\n\n        parser.is_A_on_B_bottom = test')
    assert src.count('last[key] = (stamp') == 2
    g = dict(vars(base),counts=counts,coarse=coarse)
    exec(compile(src,'<static-bin-and-exact-pose>','exec'),g)
    return g['short_step'](manager,project,box,*args,**kwargs)


def coarse_test(manager, project, box):
    return exact_test(manager,project,box,coarse=True)


def main(root):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.nice(0)==19
    s=d.s
    pools=s.runtime(Path.home()/'deployment-20261204/bottle-terminal-fp32-56',d.DR)
    d.setup()
    d.quat,=s.extract(d.DR/'utils/transformer.py',['cal_quat_dis'])
    groups={'DE':[], 'DG':[], 'late':[]}
    for a,b in d.sample_batches(root,pools,d.DR):
        groups[a['route']].append((d.load_layout(a,pools),a,b,None))
    links=iter(d.link_batches(root))
    for a,b in d.timelines(root,pools,d.DR):
        groups['late'].append((d.load_layout(a,pools),a,b,next(links)))
    result={}
    for tag,batches in groups.items():
        n=0
        for lm,a,seq,_ in batches:
            for x,_,idx in seq:
                for i in idx:
                    assert np.array_equal(a['x'][i,4],x[i,4])
                    n+=1
        refs=[d.replay(b,'native')[0] for b in batches]
        funcs={'previous':old.geometry_step, 'unchanged':exact_test, 'outside_first':coarse_test}
        timings={name:[] for name in funcs}
        for rep in range(6):
            for name in (list(funcs) if rep%2==0 else list(funcs)[::-1]):
                counts[:]=[0,0,0]
                with patch.object(base,'short_step',funcs[name]):
                    rows=[d.replay(b,'jaws') for b in batches]
                assert [z[0] for z in rows]==refs
                timings[name].append(round(sum(z[1] for z in rows),6))
                if name=='unchanged': checks,hits,_=counts
                if name=='outside_first': tests_after,kept_hits,outside=counts
        if tag=='late':
            for jaw in (0.,.79999,.8,.80001,1.):
                expected=[d.replay(b,'native',jaw)[0] for b in batches]
                with patch.object(base,'short_step',coarse_test):
                    assert [d.replay(b,'jaws',jaw)[0] for b in batches]==expected
        result[tag]=dict(snapshots=n,checks=checks,hits=hits,coarse_reject=outside,close_hits=kept_hits,close_tests=tests_after,
                         trace=hashlib.sha256(repr(refs).encode()).hexdigest(),
                         timings=timings,seconds={k:median(v) for k,v in timings.items()})
    print(json.dumps(result))


def combined():
    from sim_dojo98 import prepare
    for route in ('DE','DG'):
        run=prepare(route,0)
        methods={'formal':('reference',old.original),'previous':('motor_static',old.geometry_step),
                 'outside_first':('motor_static',coarse_test)}
        samples={k:[] for k in methods}
        def do(name,check):
            key,fn=methods[name]
            with patch.object(base,'short_step',fn):
                return run(key,check)
        ref=do('formal',True)
        for m in ('previous','outside_first'):
            assert do(m,True)['digest']==ref['digest']
        for i in range(4):
            for m in (list(methods) if i%2==0 else list(methods)[::-1]):
                t=do(m,False)
                samples[m].append(round(t['seconds'],6))
        print(json.dumps(dict(route=route,samples=samples,medians={k:median(v) for k,v in samples.items()},
                              digest=ref['digest'],values=ref['values'],setters=ref['setters'])),flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]))
    combined()
