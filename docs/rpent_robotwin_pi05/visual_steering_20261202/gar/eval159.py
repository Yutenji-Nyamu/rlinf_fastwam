"""Nineteen 192-seed conditions. Same reactive controller for all styles and strengths."""
from pathlib import Path
import sys,os,subprocess,tempfile,json,hashlib,time
M=Path(__file__).resolve().parent
G=M.parent
B=G.parents[2]
OPS=B/'ops'
D=G/'eval155ext'
sys.path[:0]=[str(M),str(D),str(OPS)]
from cfg152 import STYLES
def run(out,models,execute,small=None):
    sys.path.insert(0,str(D))
    from eval142 import bind
    from split152 import edit
    a,group=bind(OPS)
    prev=a.stage
    def stage(dst,ch):
        prev(dst,5)
        ep=dst/'episode119.py'
        txt=edit(ep.read_text(),'self.gar119 = Controller(self)',f'self.gar119 = Controller(self)\n                self.gar119.channel={ch}')
        compile(txt,str(ep),'exec')
        ep.write_text(txt)
    a.stage=stage
    audit=a.audit_guidance
    a.audit_guidance=lambda out,bank,ch,calls:audit(out,bank,5,calls)
    if execute and not small:
        from switch155 import monitor
        monitor('train159_eval')
    last,best,ninety=models
    if execute and not small:
        assert all(p.parents[1].name=='gar159-one'for p in models)
        assert last.name=='global_step_100000' and ninety.name=='global_step_90000'
    steps=[(best,[5,6,7,8,9,10,11,12,13,14,15]),(last,[5,6,7,8]),(ninety,[5,6,7,8])]
    if small:steps=[(best,[5,6,10,13])]
    out.mkdir(exist_ok=True,parents=True)
    reports=[]
    for path,order in steps:
        specs={}
        root=out/('runtime-'+path.name)
        for k in order:
            label,w=STYLES[k]
            s=dict(a.candidate(path,out,'reactive'),budget=4,channel=k,style=label,cfg=w)
            s['label']='style'+str(k)+'-'+s['label']
            specs[k]=s
        _,bank=a.q.cohort('formal',specs[5]['label'])
        seeds=bank['seeds']
        assert len(seeds)==192 and a.q.CARDS==(5,6),(len(seeds),a.q.CARDS,specs[5]['label'])
        if small:seeds=seeds[:small]
        cfg=group.plan(root,path,seeds,order,1,None,specs)
        if not small:
            from switch155 import balance
            cfg=balance(root,cfg,24)
            assert [len(l) for l in cfg['lanes']]==[8]*24
            assert len({i for lane in cfg['lanes'] for i, in lane})==192
            group.save(root/'plan.json',cfg)
        group.save(root/'styles.json',specs)
        print('159 plan',path.name,len(seeds),order,flush=True)
        if execute:
            group.execute(root,cfg,str(OPS))
            from metrics152 import evaluate
            group.save(root/'measured152.json',evaluate(out,specs))
            for rec in cfg['entries']:
                folder=Path(rec['out'])
                spec=specs[rec['budget']]
                for k in seeds:
                    dst=folder/f'seed-{k}'
                    assert (dst/'review142.mp4').stat().st_size and (dst/'executed142.npz').exists()
                    for line in (dst/'chunks.jsonl').read_text().splitlines():
                        row=json.loads(line);audit_row=row['gar_audit']
                        assert row['gar']['channel']==spec['channel'] and audit_row['style']==spec['style'] and audit_row['cfg']==spec['cfg']
                if not small:
                    r=group.load(folder/'verified.json');assert r['n']==192
                    reports.append(dict(spec,**r))
                    group.save(out/'selected152.json',reports)
    if execute and not small:
        assert len(reports)==19
        group.save(out/'overall.json',dict(groups=19,episodes=sum(r['n']for r in reports),scores=[r['success']for r in reports]))
if __name__=='__main__':
    if sys.argv[1]=='plan':
        from gar_priority117 import read,save
        source=Path(read(G/'finished.json')['raw']).parents[2]/'gar152-one/checkpoints'
        with tempfile.TemporaryDirectory(dir=G/'handoff159') as dest:
            run(Path(dest),[source/f'global_step_{s}' for s in (50000,44000,45000)],False)
            entries=[]
            for f in sorted(Path(dest).glob('runtime-*/plan.json')):
                cfg=read(f)
                entries.append(dict(groups=len(cfg['entries']),lanes=len(cfg['lanes']),episodes=sum(map(len,cfg['lanes']))))
            assert sorted(v['groups']for v in entries)==[4,4,11]
            save(M/'eval159.json',dict(trial=True,plans=entries,steps=[100000,'min_loss_distinct',90000],
                 groups=19,episodes=3648,follow=93,cards=[5,6],profiles=STYLES))
    elif sys.argv[1]=='run':
        run(G/'style-selection159',list(map(Path,sys.argv[2:])),True)
    else:raise ValueError(sys.argv[1])
