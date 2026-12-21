"""One-step GAR. Keep the verified native141 grouped runtime, isolated from M10."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import tempfile

HERE=Path(__file__).resolve().parent
NATIVE=HERE.parent/'native141'


def replace(text,before,after):
    if text.count(before)!=1:
        raise RuntimeError(f'Check evaluator version at {before!r}')
    return text.replace(before,after)


def adapt(fn,pairs):
    source=inspect.getsource(fn)
    for old,new in pairs:
        source=replace(source,old,new)
    namespace=dict(fn.__globals__)
    exec(compile(source,'one-step-'+fn.__name__,'exec'),namespace)
    return namespace[fn.__name__]


def bind(ops):
    sys.path[:0]=[str(NATIVE),str(ops.resolve(strict=True))]
    import group141 as group, gar_matrix119 as a
    accepted=json.loads((NATIVE/'accepted.json').read_bytes())
    for f,digest in accepted['files'].items():
        if hashlib.sha256((NATIVE/f).read_bytes()).hexdigest()!=digest:
            raise ValueError(f'Unverified native component {f}')
    original=a.stage
    def stage(dst,budget):
        # 5/6 are log channels, not larger guidance budgets.
        original(dst,min(budget,4))
        path=dst/'episode119.py'
        text=path.read_text()
        begin=text.index('            for target in req["gar"]["goals"]:')
        end=text.index('            before=observation["robot_state"]',begin)
        text=text[:begin]+'''            if receipt["steps"]!=1:
                raise ValueError("Expected one GAR prediction")
'''+text[end:]
        text=replace(text,'from planner119 import Planner',
                     f'sys.path.insert(0,{str(HERE)!r})\nfrom eval142_planner import Planner')
        text=replace(text,'denoising_steps=10,','denoising_steps=1,')
        hook='                block_xyz = points(self.task)'
        text=replace(text,hook,hook+'\n                self.gar119.record(state,action,block_xyz)')
        if budget==5:
            from react_eval142 import patch_source
            text=patch_source(text)
        if budget==6:
            text=replace(text,'from eval142_planner import Planner','from planner119 import Planner')
            text=replace(text,'                self.gar119.record(state,action,block_xyz)','')
            text=replace(text,'goals = self.gar119.plan(observation, 4)',
                         'goals = dict(self.gar119.plan(observation, 4),channel=6)')
        compile(text,str(path),'exec')
        path.write_text(text)
        import record142
        record142.attach(path)

    a.stage=stage
    a.audit=adapt(a.audit,[('(50, 10, 700)','(50, 1, 700)')])
    pairs=[
        ('[budget, len(goals), expected, 10]','[budget, len(goals), expected, 1]'),
        ('not 0 <= diff <= 1e-5','diff < 0')]
    fixed=adapt(a.audit_guidance,pairs)
    reactive=adapt(a.audit_guidance,pairs+[
        ('row["end"] != min(end + 50, length)','not end < row["end"] <= min(end + 50, length)'),
        ('(budget and not roles)','False')])
    def audit(folder,bank,channel,calls):
        if channel==5:
            from matrix142 import audit_reactive
            return dict(reactive(folder,bank,4,calls),reaction=audit_reactive(folder,bank,calls))
        return fixed(folder,bank,min(channel,4),calls)
    a.audit_guidance=audit
    a.candidate=adapt(a.candidate,[('gar117-','gar142-one-')])
    launch=adapt(group.execute,[("HERE/'resident141.py'",repr(str(HERE/'eval142_policy.py')))])
    def execute(root,cfg,ops):
        if os.environ.get('GAR_FRESH_DISPLAY')!='1':
            return launch(root,cfg,ops)
        # Each worker reads plan.json itself. Pass a separate plan for each budget.
        for entry in cfg['entries']:
            k=entry['budget']
            trial=root/f'split-{k}'
            trial.mkdir()
            (trial/f'k{k}').mkdir()
            stage(trial/f'k{k}',k)
            single=dict(cfg,entries=[entry])
            group.save(trial/'plan.json',single)
            launch(trial,single,ops)
    group.execute=execute
    return a,group


def probe(a,group,checkpoints):
    import resident141,eval142_policy
    eval142_policy.adapt(resident141)
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)
        specs=a.grid(checkpoints,p)
        _,bank=a.q.cohort('formal',specs[0]['label'])
        assert len(bank['seeds'])==192 and bank['task']==a.TASK
        for i,m in enumerate(checkpoints):
            root=p/f'probe-{i}'
            cfg=group.plan(root,m,bank['seeds'],range(5),1,None,specs[5*i:5*i+5])
            assert len(cfg['lanes'])==8 and all(len(lane)==24 for lane in cfg['lanes'])
            for k in range(5):
                text=(root/f'k{k}/episode119.py').read_text()
                assert 'Decoded GAR target changed' not in text and 'denoising_steps=1,' in text
    print('PLAN142',len(specs),[s['step'] for s in specs[::5]],len(bank['seeds'])*len(specs))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['select','check','plan'])
    p.add_argument('--ops',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('checkpoints',type=Path,nargs=3)
    args=p.parse_args()
    a,group=bind(args.ops)
    if args.command!='plan' and any(path.parents[1].name!='gar142-one' for path in args.checkpoints):
        raise RuntimeError('Use the single-step job for official results')
    import matrix142
    result=matrix142.run(args,a,group)
    if args.command=='select':
        from tail142 import finish
        finish(args.output.resolve())
    return result


if __name__=='__main__':
    main()
