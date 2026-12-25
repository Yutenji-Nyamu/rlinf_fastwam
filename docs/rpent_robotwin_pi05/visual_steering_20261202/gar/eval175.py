"""Separate six missing pairs only. Use the 174 normal runs as references without re-running them."""
from pathlib import Path
import sys,os,subprocess,tempfile,json,hashlib,time
M=Path(__file__).resolve().parent
G=M.parent
B=G.parents[2]
OPS=B/'ops'
D=G/'eval174ext'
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
        txt=txt.replace('horizon=50,','horizon=100,').replace('actions.shape!=(50,14)','actions.shape!=(100,14)')
        token='from robots.robotwin.pi05 import Pi05VLAClient, policy_input'
        txt=edit(txt,token,f'sys.path.insert(0,{str(D)!r})\nfrom bind174 import contract\ncontract()\n'+token)
        assert 'horizon=100,'in txt and 'actions.shape!=(100,14)'in txt
        compile(txt,str(ep),'exec')
        ep.write_text(txt)
    a.stage=stage
    audit=a.audit_guidance
    a.audit_guidance=lambda out,bank,ch,calls:audit(out,bank,5,calls)
    if execute and not small:
        import switch155
        switch155.W=G/'handoff174'
        from switch155 import monitor
        monitor('extra175_telemetry')
    last,best,ninety=models
    if execute and not small:
        assert all(p.parents[1].name=='gar174-one'for p in models)
        assert last.name=='global_step_100000' and ninety.name=='global_step_90000'
    steps=[(last,[6,7,8]),(ninety,[6,7,8])]
    if small:raise ValueError('Use plan mode for testing')
    out.mkdir(exist_ok=True,parents=True)
    reports=[]
    for path,order in steps:
        specs={}
        root=out/('runtime175-'+path.name)
        for k in [5]+order:
            label,w=STYLES[k]
            s=dict(a.candidate(path,out,'reactive'),budget=4,channel=k,style=label,cfg=w)
            s['label']='style'+str(k)+'-'+s['label']
            specs[k]=s
        _,bank=a.q.cohort('formal',specs[5]['label'])
        seeds=bank['seeds']
        assert len(seeds)==192 and a.q.CARDS==(5,6),(len(seeds),a.q.CARDS,specs[5]['label'])
        if small:seeds=seeds[:small]
        if execute:
            base=out/'rollouts'/specs[5]['label']/'formal/A'
            assert group.load(base/'verified.json')['n']==192
        cfg=group.plan(root,path,seeds,order,1,None,specs)
        if not small:
            from switch155 import balance
            cfg=balance(root,cfg,24)
            assert [len(l) for l in cfg['lanes']]==[8]*24
            assert len({i for lane in cfg['lanes'] for i, in lane})==192
            group.save(root/'plan.json',cfg)
        group.save(root/'styles.json',{k:specs[k] for k in order})
        print('159 plan',path.name,len(seeds),order,flush=True)
        if execute:
            group.execute(root,cfg,str(OPS))
            from metrics174 import evaluate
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
                    group.save(out/'extra175.json',reports)
    if execute and not small:
        assert len(reports)==6
        base=group.load(out/'selected152.json')
        union=base+reports
        assert len(base)==6 and len({r['label'] for r in union})==12
        assert {x['style']for x in union}=={s[0]for k,s in STYLES.items()if 5<=k<=8}
        assert all(r['n']==192 and r['cfg']==1 for r in union)
        group.save(out/'matrix175.json',dict(groups=len(union),episodes=sum(r['n']for r in union),
            records=[{k:r[k] for k in ('label','style','n','cfg','success','checkpoint')} for r in union]))
if __name__=='__main__':
    if sys.argv[1]=='plan':
        from gar_priority117 import read,save
        source=Path(read(G/'finished.json')['raw']).parents[2]/'gar170-one/checkpoints'
        with tempfile.TemporaryDirectory(dir=G/'handoff174') as dest:
            run(Path(dest),[source/f'global_step_{s}' for s in (100000,93000,90000)],False)
            entries=[]
            for f in sorted(Path(dest).glob('runtime175-*/plan.json')):
                cfg=read(f)
                entries.append(dict(groups=len(cfg['entries']),lanes=len(cfg['lanes']),episodes=sum(map(len,cfg['lanes']))))
            assert sorted(v['groups']for v in entries)==[3,3]
            save(G/'handoff174/extra-plan175.json',dict(trial=True,plans=entries,steps=[100000,90000],
                 groups=6,episodes=1152,base_groups=6,total_groups=12,cards=[5,6],profiles={k:STYLES[k] for k in (6,7,8)}))
    elif sys.argv[1]=='run':
        run(G/'handoff174/style-selection159',list(map(Path,sys.argv[2:])),True)
    else:raise ValueError(sys.argv[1])
