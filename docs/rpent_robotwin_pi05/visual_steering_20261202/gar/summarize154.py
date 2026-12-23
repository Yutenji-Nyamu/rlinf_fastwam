"""Build a paired result table from the per-episode exports. Usage: summarize154.py input_dir output_dir."""
from pathlib import Path
import csv,sys,json,statistics as st,collections
src,out=map(Path,sys.argv[1:3])
def med(seq):
    v=[z for z in seq if z is not None]
    return round(st.median(v),3)if v else None
def read(p):return json.loads((src/p).read_bytes())
def emit(k,d):(out/k).write_text(json.dumps(d,ensure_ascii=False,indent=1)+'\n',encoding='utf8')
labels=['normal','fast','careful','lift_high','none']+['fast','careful','lift_high']*2
cfg=[1]*4+[0]+[1.5]*3+[2]*3
summary={}
with (src/'rollouts154.tsv').open('w',encoding='utf8',newline='') as f:
    writer=csv.writer(f,delimiter='\t',lineterminator='\n')
    cols='seed ok steps calls points pick_near handle_near approach_steps sustained_mm drawer_mm move50_mm near_speed seconds cpu'.split()
    writer.writerow(['checkpoint','channel','style','CFG']+cols+['first_close','close_gap_mm','opening','opening_xy_mm','opening_z_mm','lane'])
    for step in [44000,50000,45000]:
        filename=f'case154-{step}.json'
        if not (src/filename).exists():continue
        a=read(filename)
        rows={int(k):{int(i):r for i,r in v.items()}for k,v in a['rows'].items()}
        ids=sorted(set.intersection(*map(set,rows.values())))
        batches=a['batches']
        t=summary[step]=dict(epoch=a['time'],common=len(ids),conditions={},batches=len(batches),shadow=sum(x[2]for x in batches),
            mismatch=sum(x[3]for x in batches),rows4=sum(x[1]==4 for x in batches),
            solo=sum(x[0]==1 for x in batches),wall4=med(x[4]for x in batches if x[1]==4))
        baseline=rows[5]
        for k,v in sorted(rows.items()):
            for i,r in sorted(v.items()):
                op=r['release'] or ['']*7
                writer.writerow([step,k,labels[k-5],cfg[k-5]]+[r[n]for n in cols]+[r['close'][0],r['close'][2],op[0],op[4],op[5],r['timing'][2]])
            ok=[i for i in ids if v[i]['ok']]
            both=[i for i in ok if baseline[i]['ok']]
            losses=[i for i in ids if baseline[i]['ok']and not v[i]['ok']]
            def delta(n):
                return [v[i][n]-baseline[i][n] for i in both if v[i][n]!=None and baseline[i][n]!=None]
            ds=delta('steps')
            t['conditions'][k]=dict(style=labels[k-5],cfg=cfg[k-5],n=len(v),success=sum(r['ok']for r in v.values()),common_win=len(ok),
                steps=med(v[i]['steps']for i in ok),n_both=len(both),delta={n:med(delta(n))for n in ['steps','pick_near','handle_near','approach_steps','sustained_mm','far','near']},
                faster=sum(x<0 for x in ds),slower=sum(x>0 for x in ds),higher=sum(x>0 for x in delta('sustained_mm')),
                lost=losses,gain=[i for i in ok if not baseline[i]['ok']],drift=[i for i in losses if v[i]['move50_mm']>60],
                low=[i for i in losses if v[i]['sustained_mm']<45],run=med(v[i]['timing'][1] for i in ids),
                plan_cpu=med(v[i]['cpu']for i in ids),build=med(v[i]['timing'][0] for i in ids),video=sum(r['video'] for r in v.values()))
        paid=collections.Counter()
        for v in rows.values():
            for r in v.values():paid[r['timing'][2]]+=sum(r['timing'][:2])
        t['lane_s']={l:round(n,1) for l,n in sorted(paid.items())}
        print(step,len(ids),[(k,v['n'],v['success'])for k,v in t['conditions'].items()])
lines=(src/'rollouts154.tsv').read_text().splitlines()
for ch in (5,7,9,11,13,15):
    block=[q for q in lines[1:] if int(q.split('\t')[1]) in (ch,ch+1) and q.startswith('44000\t')]
    (out/f'rollouts154-{ch}.tsv').write_text('\n'.join([lines[0]]+block)+'\n',encoding='utf8')
for step in [50000,45000]:
    for ch in [5,7]:
        block=[q for q in lines[1:] if int(q.split('\t')[1]) in (ch,ch+1) and q.startswith(str(step)+'\t')]
        if block:(out/f'rollouts154-{step}-{ch}.tsv').write_text('\n'.join([lines[0]]+block)+'\n',encoding='utf8')
emit('evidence154.json',summary)
tests=read('interventions154.json')
result={}
for chan,route in sorted({(v['k'],v['route'])for v in tests}):
    batch=[v['results']for v in tests if v['k']==chan and v['route']==route]
    names={k for r in batch for k,x in r.items()if isinstance(x,dict)}
    rec=result[str(chan)+'_'+route]=dict(n=len(batch))
    for n in sorted(names):
        selected=[r[n]for r in batch if n in r]
        rec[n]=dict(n=len(selected),won=sum(x['ok']for x in selected),stable=sum(x['stable']and x['ok']for x in selected),
                    saved=med(r['base']['n']-r[n]['n']for r in batch if 'base'in r))
    rec['any_pass']=sum(any(v['ok'] and v['stable']for v in r.values() if isinstance(v,dict))for r in batch)
    print(chan,route,rec)
emit('controls154.json',result)
