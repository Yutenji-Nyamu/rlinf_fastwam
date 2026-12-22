"""Rebuild the six original 48k passes without needing the other two checkpoints.
The default only stages a plan. Explicit --run uses the original two-card runtime.
"""
from pathlib import Path
import argparse
import hashlib
import sys

SHA48 = '76d2d4aafd06509877de233b4d518a0498c7575911144250799965cd4edfa037'

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ['deploy','model','output']:
        parser.add_argument(key, type=Path)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    b = args.deploy.resolve(strict=True)
    g = b/'size-ranking-1207/cabinet-priority/gar117'
    model = args.model.resolve(strict=True)
    out = args.output.resolve()
    sys.path[:0] = list(map(str, (g/'eval143', b/'ops')))
    from eval142 import bind
    a,group = bind(b/'ops')
    if a.q.B.resolve() != b:
        raise ValueError('Configure size_runtime.B for this deployment first')
    signature = hashlib.sha256()
    with (model/'actor/model_state_dict/full_weights.pt').open('rb') as f:
        for block in iter(lambda:f.read(4<<20), b''):
            signature.update(block)
    if signature.hexdigest()!=SHA48:
        raise ValueError('Wrong 48k model or Git LFS pointer')
    parts = [dict(a.candidate(model,out,f'guided-k{k}'),budget=k) for k in range(5)]
    parts.append(dict(a.candidate(model,out,'reactive'),budget=4,channel=5))
    _,bank = a.q.cohort('formal',parts[0]['label'])
    if parts[0]['step']!=48000 or len(set(bank['seeds']))!=192 or bank['task']!=a.TASK:
        raise ValueError('Wrong model or cohort')
    out.mkdir(exist_ok=False,parents=True)
    root = out/'runtime-48000'
    group.save(out/'candidates-all.json',parts)
    order = [0,5,1,2,3,4]
    cfg = group.plan(root,model,bank['seeds'],order,1,None,parts)
    assert [e['budget'] for e in cfg['entries']]==order
    assert [len(l) for l in cfg['lanes']]==[24]*8
    for k in order:
        f=root/f'k{k}/episode119.py'
        compile(f.read_bytes(),str(f),'exec')
    print('48k plan, channels',order,'episodes',192*len(parts),flush=True)
    if not args.run:
        return
    group.execute(root,cfg,str(b/'ops'))
    for ch,spec in enumerate(parts):
        folder=out/'rollouts'/spec['label']/'formal/A'
        report={**spec,**group.load(folder/'verified.json')}
        assert report['n']==192
        for seed in bank['seeds']:
            episode=folder/f'seed-{seed}'
            assert (episode/'review142.mp4').stat().st_size>0 and (episode/'review142.json').is_file()
        if report.get('degraded'):
            raise RuntimeError('See the runtime fallbacks')
        group.save(out/(spec['label']+'.json'),report)
        print(ch,report['success'],report['calls'])

if __name__=='__main__':
    main()
