"""Create an isolated set of retimed commands, state traces and semantic events, ready for capture152."""
from pathlib import Path
import sys,json,hashlib,shutil
import statistics as st
from collections import Counter
from switch155 import M,read,write
if sys.argv[1] in ('start','check'):
    import runmaterial147 as host
    sys.exit(host.call('select155.py',sys.argv[1]))
import numpy as np
med=lambda it:round(st.median(it),3)
def typed(k):
    if k.startswith('fast')or k=='air':return 'fast'
    if k.startswith('careful')or k=='precise':return 'careful'
    if k.startswith(('lift_high','land','bridge','clear','crest','climb','settle','ramp','fine')):return 'lift_high'
def ready(f,tag):
    with np.load(f)as d:
        events=json.loads(str(d['events']));j=events['release'][0]-1
        assert len(d['commands'])==len(d['clock']) and min(np.diff(d['clock']))>0
        assert np.isfinite(d['commands']).all() and d['commands'].shape[1]==14
        assert len(d['tcp'])==len(d['xyz'])>j
        return np.asarray(d['tcp'][j,:3]),d['commands'],events
def choose(save):
    rows=read(M/'frames152/manifest.json')
    bank={r['seed']:r for r in rows if r['style']=='lift_high'}
    assert len(bank)==34
    dst=M/'style-bank155-final'
    if save:dst.mkdir(exist_ok=True)
    report=[];manifest=[];unresolved=[];expts={}
    scores={}
    for seed,meta in sorted(bank.items()):
        original=M/f'variants152/{seed}-normal.npz'
        tip,q,e=ready(original,'normal')
        values={};files={}
        for folder in ['teachers155','bridge155','land155','clear155','crest155','climb155','settle155','ramp155','fine155','contact155','near155']:
            file=M/folder/f'{seed}.json'
            if not file.exists():continue
            for k,v in read(file).items():
                assert k not in values
                values[k]=v
                files[k]=file.with_name(f'{seed}-{k}.npz')
                bucket=expts.setdefault(k,[0,0,0])
                bucket[0]+=1;bucket[1]+=int(v['success']);bucket[2]+=int(v['success']and v['stable'])
        b=values['normal']
        for style in ('fast','careful','lift_high'):
            retained=[]
            for tag,v in values.items():
                if typed(tag)!=style or not (v['success'] and v['stable']):continue
                xyz,u,h=ready(files[tag],tag)
                err=round(float(np.linalg.norm(tip-xyz)*1000),2)
                if abs(v['release_z']-b['release_z'])>=10 or v['release_xy']>b['release_xy']+5 or err>12:continue
                with np.load(files[tag])as tape:
                    if not (tape['xyz'][h['across'][0]-1:h['release'][0],6]==3).all():continue
                if style=='fast':
                    if v['n']>=b['n']:continue
                    delta=max(abs(v[t+'_near']-b[t+'_near'])for t in ('item','handle'))
                    dv=max(abs(v[t+'_near_v']-b[t+'_near_v'])for t in ('item','handle'))
                    rank=(delta>1 or dv>.8,v['n'],dv)
                if style=='careful':
                    if v['n']<=b['n']:continue
                    gain=min(v[t+'_near']-b[t+'_near']for t in ('item','handle'))
                    if gain<=0:continue
                    rank=(abs(v['n']-b['n']-40),-gain)
                if style=='lift_high':
                    z=v['z']-b['z']
                    if z<=20 or abs(v['release_z']-b['release_z'])>=10 or v['release_xy']>b['release_xy']+5 or err>12:continue
                    # Check full pre-lift motion and original release commands including both arms.
                    assert np.array_equal(u[:h['lift'][0]-1],q[:e['lift'][0]-1])
                    assert np.array_equal(u[h['release'][0]-3:],q[e['release'][0]-3:])
                    rank=(-z,err)
                retained.append((rank,tag,err))
            if not retained:
                unresolved.append([style,seed]);continue
            _,k,error=min(retained)
            v=values[k];old=values['old_'+style]
            metrics={key:round(v[key]-b[key],3)for key in b if key not in ('success','stable') and v[key]!=None and b[key]!=None}
            before={key:round(old[key]-b[key],3)for key in metrics if old[key]!=None}
            report.append(dict(seed=seed,style=style,selected=k,delta=metrics,prior=before,step=v['n'],base=b['n'],old=old['n'],release_tcp_mm=error))
            data=files[k];digest=hashlib.sha256(data.read_bytes()).hexdigest()
            key=f'{seed}-{style}'
            name=key+'.npz'
            if save:
                shutil.copy2(data,dst/name)
                assert hashlib.sha256((dst/name).read_bytes()).hexdigest()==digest
            manifest.append(dict(style=style,seed=seed,episode=meta['episode'],tag=k,key=key,path=dst.name+'/'+name,sha256=digest,**v))
    for style in ('fast','careful','lift_high'):
        s=[r for r in report if r['style']==style]
        row=dict(count=len(s),used=dict(Counter(r['selected']for r in s)),max_tcp_mm=max(r['release_tcp_mm']for r in s))
        for field in ('base','step','old','release_tcp_mm'):row[field]=med(r[field]for r in s)
        for field in ('delta','prior'):row[field]={k:med(r[field][k]for r in s if k in r[field])for k in s[0][field]}
        scores[style]=row
        print(style,len(s),row['used'],row['step'],[row['delta'][k]for k in ('n','item_near','handle_near','z','release_z')],flush=True)
    summary=dict(choices=report,missing=unresolved,scores=scores,tests=expts)
    print('missing',unresolved,flush=True)
    if save:
        assert len(manifest)==102 and not unresolved
        write(dst/'manifest.json',manifest)
        write(dst/'report.json',summary)
    write(M/'choices155.json',summary)
choose(sys.argv[2]=='start')
