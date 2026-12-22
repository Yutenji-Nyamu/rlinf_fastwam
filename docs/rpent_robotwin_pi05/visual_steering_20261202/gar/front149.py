"""Re-evaluate only the frozen 48k policy on the original 192 seeds, new reactive controller."""
from pathlib import Path
import sys,json,tempfile,os
G=Path(__file__).resolve().parents[1]
OPS=G.parents[2]/'ops'
sys.path.insert(0,str(G/'eval148'))
from eval142 import bind

def run(out,execute):
    a,group=bind(OPS)
    raw=Path(group.load(G/'finished.json')['raw'])
    model=raw.parents[2]/'gar143-one/checkpoints/global_step_48000'
    assert group.load(model/'size_policy.json')['gar_guided']
    spec=dict(a.candidate(model,out,'reactive'),budget=4,channel=5)
    _,bank=a.q.cohort('formal',spec['label'])
    assert len(set(bank['seeds']))==192 and a.q.CARDS==(5,6)
    root=out/'runtime-48000'
    cfg=group.plan(root,model,bank['seeds'],[5],1,None,{5:spec})
    assert [len(q) for q in cfg['lanes']]==[24]*8
    assert 'from verify148 import Controller' in (root/'k5/episode119.py').read_text()
    group.save(out/'candidates-all.json',[spec])
    print('FRONT149',model,192,execute,flush=True)
    if not execute:return
    assert os.environ['CUDA_VISIBLE_DEVICES']=='5,6'
    group.execute(root,cfg,str(OPS))
    folder=Path(cfg['entries'][0]['out'])
    report=dict(spec,**group.load(folder/'verified.json'))
    assert report['n']==192
    for seed in bank['seeds']:
        case=folder/f'seed-{seed}'
        assert (case/'review142.mp4').stat().st_size and (case/'review142.json').is_file()
    group.save(out/'overall.json',report)
    print('FRONT149 RESULT',report['success'],report['calls'],flush=True)

if __name__=='__main__':
    if sys.argv[1]=='check':
        with tempfile.TemporaryDirectory() as d:run(Path(d),False)
    else:
        assert sys.argv[1]=='start'
        run(G/'one-selection149front',True)
