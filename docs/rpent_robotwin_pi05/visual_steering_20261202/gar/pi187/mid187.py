"""Pi187 step 50k. One exclusive two-card panel and one 48-pair CPU diagnostic."""
from pathlib import Path
import sys,os,time,shutil,json,subprocess
from unittest.mock import patch
HERE=Path(__file__).resolve();BASE=HERE.parent.parent/'five182'
if __name__=='__main__' and sys.argv[1:2]==['one']:
    sys.path.insert(0,str(BASE))
    import follow182 as f
    selected={r['name']for r in json.loads((HERE.parent/'daily48.json').read_bytes())['selected']}
    original=f.cases
    def focused(mode):
        for row in original(mode):
            if row[0]['name']in selected:yield row
    with patch.object(f,'cases',focused):
        f.run(Path(sys.argv[2]),Path(sys.argv[3]),'joint')
    sys.exit(0)

import suite187 as a
from suite187 import w,mid,styles
import follow182 as follow
STEP=50000
ROOT=a.H/'pi187/mid50'
CK=w.JOBS/'gar187-five/checkpoints/global_step_50000'
OUT=a.U/'ten-mid-gar187-five-50000'
AUTO=ROOT/'autonomous'
REG=ROOT/'reaction'
STYLE=ROOT/'styles'
def plan():
    labels=w.read(a.R/'daily48.json')['selected']
    assert len(set(e['name'] for e in labels))==48
    assert len(a.manifest())==240 and sum(len(styles.bank(t)) for t in range(5))==48
    assert mid.ev is w and w.CARDS==(5,6)
    assert (BASE/'halfroll182.py').is_file()
    return dict(ck=STEP,review=240,autonomous=240,reactive=240,extra_styles=144,physics=864,
        follow_pairs=len(labels),follow_generations=sum(1+e['branches']for e in labels),caps=[3,12 if STEP>=150000 else 10],gpu=list(w.CARDS),sim=a.RESIDENT_LANES,requests=a.REQUEST_CAP)
def pin():
    assert w.read(CK/'size_complete.json')['step']==STEP
    rev=w.revision(CK)
    copy=ROOT/'pinned'/CK.name
    for name in ['size_policy.json','actor/model_state_dict/full_weights.pt']:
        dst=copy/name
        dst.parent.mkdir(parents=True,exist_ok=True)
        if not dst.exists():
            stage=dst.with_suffix('.part')
            shutil.copyfile(CK/name,stage)
            stage.replace(dst)
    assert w.revision(copy)==rev and (copy/'size_policy.json').read_bytes()==(CK/'size_policy.json').read_bytes()
    w.save(ROOT/'pinned.json',dict(sha256=rev,step=STEP))
    return rev
def cpu(ck,out):
    import follow182 as f
    if not out.exists():
        w.save(out.parent/'cases.json',dict(groups=48))
        with patch.object(f,'__file__',str(HERE)):f.launch(ck,out,'joint')
    r=w.read(out)
    assert {x['name']for x in r['rows']}=={e['name']for e in w.read(a.R/'daily48.json')['selected']}
    assert r['groups']==48 and r['step']==ck.name
    return dict(pairs=48,probes=r['probes'],hits=sum(x['gain']>=.5 for x in r['rows']))
def work(rev):
    for d in (AUTO,REG,STYLE):d.mkdir(exist_ok=True)
    real=w.launch
    def use(client,cmd,cfg,log):
        if client:
            assert cmd[2]==BASE/'rollout182.py'
            cmd=[*cmd[:2],BASE/'halfroll182.py',*cmd[3:]]
        return real(client,cmd,cfg,log)
    with patch.object(w,'Q',ROOT/'wave.json'),patch.object(w,'launch',use),w.servers(REG,CK,rev,12)as pool:
        for t,p in enumerate(mid.PANEL):
            with mid.match(t,mid.OFFICIAL/p['task']/'bank.json'):
                w.group(REG,t,[5],pool,24,rev,48,[(AUTO,rev,[5])],same_model=True)
        subset=[dict(p,seeds=styles.bank(t))for t,p in enumerate(mid.PANEL)]
        with patch.object(mid,'PANEL',subset):
            for t,p in enumerate(subset):
                with mid.match(t,mid.OFFICIAL/p['task']/'bank.json'):
                    w.group(STYLE,t,[6,7,8],pool,24,rev,len(p['seeds']))
    w.idle()
def verify(rev):
    data=[]
    for t,p in enumerate(mid.PANEL):
        for s in p['seeds']:
            d=AUTO/str(t)/'5'/str(s)
            assert not (d/'reaction.jsonl').stat().st_size
            auto=w.read(d/'result.json');react=w.read(REG/str(t)/'5'/str(s)/'result.json')
            agent=w.read(OUT/f'{t}-{s}-pi/result.json')
            assert agent['revision']==auto['checkpoint']==react['checkpoint']==rev and agent['protocol']==('budget12' if STEP>=150000 else 'budget10')
            assert auto['complete'] and react['complete'] and auto['seed']==react['seed']==agent['seed']==s
            assert len(auto['events'])==len(auto['calls'])==(auto['steps']+159)//160
            style=[int(react['success'])] if s in styles.bank(t) else []
            if style:
                for ch in (6,7,8):
                    r=w.read(STYLE/str(t)/str(ch)/str(s)/'result.json')
                    assert r['channel']==ch and r['checkpoint']==rev and r['complete'] and r['seed']==s
                    style.append(int(r['success']))
            data.append([t,s,int(auto['success']),int(react['success']),int(agent['success']),agent['calls'],style])
    assert len(data)==240 and sum(bool(i[-1])for i in data)==48
    return dict(columns=['t','seed','pure','function','astra','calls','style'],rows=data)
def execute():
    w.idle()
    ROOT.mkdir(exist_ok=True);OUT.mkdir(exist_ok=True)
    rev=pin()
    meta=OUT/'model187.json'
    if meta.exists():assert w.read(meta)['sha256']==rev
    w.save(meta,dict(sha256=rev,ck=STEP,model='gar187-five'))
    cpu_log=ROOT/'follow.log'
    with cpu_log.open('ab')as fl:
        proc=subprocess.Popen([sys.executable,'-Bu',HERE,'follow'],cwd=a.R,stdout=fl,stderr=fl,
                            env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
    try:
        w.save(OUT/'usage.json',a.review(CK,rev,OUT))
        w.idle()
        work(rev)
        w.save(ROOT/'three.json',verify(rev))
        from three187 import compare
        w.save(ROOT/'paired-report.json',compare(OUT,AUTO,REG,mid.PANEL,rev))
        assert proc.wait()==0
        w.save(ROOT/'done.json',dict(**plan(),sha256=rev,time=time.time(),follow=w.read(ROOT/'hits.json')))
    finally:
        if proc.poll()is None:proc.wait()
if __name__=='__main__':
    if sys.argv[1:]==['check']:
        print(plan())
        original=follow.cases
        want={r['name']for r in w.read(a.R/'daily48.json')['selected']}
        found=[(r['name'],r['stage'])for r,*_ in original('joint',True) if r['name']in want]
        assert len(found)==len(set(found))==48
        print('all keys',len(found))
    elif sys.argv[1:]==['follow']:w.save(ROOT/'hits.json',cpu(CK,ROOT/'result.json'))
    elif sys.argv[1:]==['run']:execute()
    else:raise ValueError(sys.argv)
