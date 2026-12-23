"""Use independent eval155 channels 7, 11, 14 for 44k careful CFG 3, 5, 7."""
import sys,json,time,shutil,subprocess,tempfile,os,hashlib
from pathlib import Path
from switch155 import G,M,W,BASE,B,S,OPS,read,write,balance,monitor
ENVROOT=G/'eval155'
OUT=S/'careful155'
scales={7:3.,11:5.,14:7.}
def provision():
    ENVROOT.mkdir(exist_ok=True)
    for f in (G/'eval152').iterdir():
        if not f.is_file() or f.suffix not in ('.py','.json','.npz'):continue
        shutil.copyfile(f,ENVROOT/f.name)
    src=(ENVROOT/'cfg152.py').read_text()
    write(ENVROOT/'scale155.py',src+'\nSTYLES.update('+repr({k:('careful',w)for k,w in scales.items()})+')\n')
    v=ENVROOT/'eval142_policy.py'
    text=v.read_text().replace('from cfg152 import','from scale155 import')
    assert 'if len(rows)>8:' in text and text.count('from scale155 import')>=2
    compile(text,'policy','exec')
    write(v,text)
def matrix(out,execute=False):
    sys.path.insert(0,str(ENVROOT))
    from eval142 import bind
    from scale155 import STYLES
    from split152 import edit
    a,group=bind(OPS)
    stage0=a.stage
    def stage(d,k):
        stage0(d,5)
        ep=d/'episode119.py'
        txt=edit(ep.read_text(),'self.gar119 = Controller(self)',f'self.gar119 = Controller(self)\n                self.gar119.channel={k}')
        compile(txt,str(ep),'exec')
        ep.write_text(txt)
    a.stage=stage
    audit=a.audit_guidance
    a.audit_guidance=lambda out,bank,ch,calls:audit(out,bank,5,calls)
    path=Path(read(BASE/'plan.json')['model'])
    assert path.name=='global_step_44000' and (path/'actor/model_state_dict/full_weights.pt').stat().st_size>0
    root=out/('runtime-'+path.name)
    specs={}
    for k,w in scales.items():
        assert STYLES[k]==('careful',w)
        v=dict(a.candidate(path,out,'reactive'),budget=4,channel=k,style='careful',cfg=w)
        v['label']='careful-cfg'+str(int(w))+'-'+v['label']
        specs[k]=v
    _,bank=a.q.cohort('formal',specs[7]['label'])
    seeds=bank['seeds']
    assert len(seeds)==192 and a.q.CARDS==(5,6)
    if not (root/'plan.json').exists():
        cfg=group.plan(root,path,seeds,list(scales),1,None,specs)
        cfg=balance(root,cfg,None if execute else 24)
        write(root/'plan.json',cfg)
        write(root/'styles.json',specs)
    else:
        cfg=read(root/'plan.json')
    assert sorted(z[0]for l in cfg['lanes']for z in l)==sorted(seeds)
    assert [e['budget'] for e in cfg['entries']]==list(scales)
    if not execute:
        import numpy as np
        import scale155
        y=np.array([[-2.],[4.]])
        for k,w in scales.items():
            assert scale155.combine(y,1,w)[0,0]==-2+6*w
        print('dry',len(seeds),[STYLES[k]for k in scales],len(cfg['lanes']),flush=True)
        return
    monitor('careful')
    if not (root/'verified.json').exists():group.execute(root,cfg,str(OPS))
    from metrics152 import paired,sample,widths
    ref=Path(read(BASE/'plan.json')['entries'][0]['out'])
    base={i:sample(ref/f'seed-{i}') for i in seeds}
    result=[]
    for rec in cfg['entries']:
        d=Path(rec['out']);k=rec['budget']
        rows={}
        for i in seeds:
            folder=d/f'seed-{i}'
            rows[i]=sample(folder)
            assert (folder/'review142.mp4').stat().st_size>0
            for line in (folder/'chunks.jsonl').read_text().splitlines():
                r=json.loads(line)
                a=r['gar_audit']
                assert a['style']=='careful' and a['cfg']==scales[k] and a['branches']==2 and r['gar']['channel']==k
        report=paired(rows,base)
        assert read(d/'verified.json')['success']==report['success'] and report['count']==192
        result.append(dict(cfg=scales[k],width=widths(d),**report))
    write(out/'overall.json',dict(groups=3,episodes=576,paired=result))
if __name__=='__main__':
    if sys.argv[1] in ('start','check'):
        provision()
        from run152 import PY,ENV
        subprocess.run([PY,'-Bu',__file__,'plan'],env=dict(ENV,CUDA_VISIBLE_DEVICES=''),cwd=B,check=True)
        hook=(M/'resume152.py').read_text()
        assert hook.index('extension154.py')<hook.index('careful155.py')<hook.index('resume152original154')
        if sys.argv[1]=='start':
            write(W/'careful.json',dict(step=44000,styles=scales,n=576,after='style154x19',before='resume149a',limit=700,time=time.time()))
    elif sys.argv[1]=='plan':
        with tempfile.TemporaryDirectory()as temp:matrix(Path(temp))
    elif sys.argv[1]=='run':
        assert (G/'handoff154/finished.json').is_file()
        matrix(OUT,True)
