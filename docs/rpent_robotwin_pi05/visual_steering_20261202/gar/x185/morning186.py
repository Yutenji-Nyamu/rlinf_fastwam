"""Read-only report from the X186 50k native EE evaluation; partial styles are kept separate."""
import json,statistics,os,time
from pathlib import Path
from collections import Counter
L=Path(__file__).resolve().parent.parent
H=L.parents[1]/'handoff182'
P=H/'poolplus186/full/x186'
E=P/'eval/step-050000'
F=E/'scores'
def read(p):return json.loads(p.read_bytes())
def ts(p):return time.strftime('%m-%d %H:%M:%S',time.localtime(p.stat().st_mtime))
def med(it):
    a=list(it)
    return round(statistics.median(a),7) if a else None
def paired(rows):
    return {k:sum(int(r[k]) for r in rows) for k in ('native','autonomous','reactive')}|dict(n=len(rows))
def timing(rs):
    keys=['reset_s','execution_s','preview_s','policy_s','pixels_s','wall']
    values={key:round(sum(i[key] for i in rs),3) for key in keys}
    s=sum(i['steps'] for i in rs)
    p=Counter()
    for i in rs:p.update(i['planner'])
    return dict(sum_of_worker_seconds=values,total_steps=s,calls=sum(len(i['calls']) for i in rs),
        plan_stats=dict(p),planned_s_share=round(p['solved_seconds']/values['wall'],5),steps_med=med(i['steps']for i in rs),
        time_med={key:med(i[key]for i in rs) for key in keys},
        solved_ms=round(1000*p['solved_seconds']/max(1,p['solved']),3),
        speed_ms=round(1000*values['wall']/s,3),
        guided_episodes=sum(any(c['decision']['gar']['goals'] for c in i['calls']) for i in rs))
def follow(folder,rev):
    rep=read(folder/'report.json')
    receipt=read(folder/'done.json')
    assert rep['revision']==receipt['revision']==rev and rep['groups']==778 and rep['outputs']==3215
    def summarize(rows):
        large=[r['hand']['mm']for r in rows if r['hand']['mm']['target_gap']>=10]
        angles=[r['hand']['deg']for r in rows if r['hand']['deg']['target_gap']>=5]
        def a(x):
            return dict(n=len(x),target=med(r['target_gap']for r in x),produced=med(r['predicted_gap']for r in x),
                gain=med(r['target_gain'] for r in x),gain_half=sum(r['target_gain']>=.5 for r in x),
                within_10pct=sum(.9<=r['target_gain']<=1.1 for r in x),delta_error=med(r['mean_error']for r in x))
        return dict(n=len(rows),mm=a(large),deg=a(angles))
    rows=rep['rows']
    return {'total':summarize(rows),'groups':rep['groups'],'outputs':rep['outputs'],'finished':ts(folder/'done.json'),
        'tasks':[summarize([r for r in rows if int(r['stage'][0])==t])for t in range(5)],
        'by_stage':{k:summarize([r for r in rows if r['stage']==k])for k in rep['summary'] if k!='all'}}
def main():
    report=dict(at=time.strftime('%m-%d %H:%M:%S'),trained=ts(P/'run/done.json'),core_complete=ts(F/'core-4.json'),tasks=[],follow={},fields={})
    reports=report['tasks']
    allrows=[]
    runs={'reactive':[],'autonomous':[]}
    for t in range(5):
        j=read(F/f'core-{t}.json')
        assert j['n']==48 and len({r['seed']for r in j['rows']})==48
        rev=j['revision']
        rows=j['rows'];allrows.extend(rows)
        out=dict(task=j['task'],full=paired(rows),outside=paired([r for r in rows if r['outside_pool']]),
            rescues=j['rescued'],regressions=j['regressions'],failed_both=j['both_failed'],finished=ts(F/f'core-{t}.json'),styles={})
        for mode in runs:
            rs=[read(F/mode/str(t)/'5'/str(v['seed'])/'result.json')for v in rows]
            assert all(v['complete']and v['settle']==200 and v['success']==r[mode] for v,r in zip(rs,rows))
            runs[mode].extend(rs)
            out[mode]=dict(stable=j[mode]['stable'],**timing(rs))
        for c in range(6,9):
            group=F/'reactive'/str(t)/str(c)
            rs=[(r,read(group/str(r['seed'])/'result.json'))for r in rows if (group/str(r['seed'])/'result.json').is_file()]
            assert all(v['settle']==200 and v['complete'] and v['channel']==c and u['seed']==v['seed']for u,v in rs)
            out['styles'][str(c)]=dict(n=len(rs),passed=sum(v['success']for u,v in rs),
                stable=sum(v['success']and v['stable']for u,v in rs),rescued=sum(not u['reactive'] and v['success']for u,v in rs),
                regressed=sum(u['reactive'] and not v['success'] for u,v in rs),
                success_steps=med(v['steps']for u,v in rs if v['success']),
                paired_steps_change=med(v['steps']-runs['reactive'][-48:][rows.index(u)]['steps']for u,v in rs if v['success'] and u['reactive']))
        reports.append(out)
    report.update(full=paired(allrows),outside=paired([r for r in allrows if r['outside_pool']]),modes={k:timing(v) for k,v in runs.items()},
         styles_done=sum(r['n']for x in reports for r in x['styles'].values()),revision=rev,core_rows=allrows)
    def vs_pi(indices):
        pi=[read(H/'joint/scores/180000'/str(i//48)/'5'/str(allrows[i]['seed'])/'result.json')for i in indices]
        xx=[runs['reactive'][i]for i in indices]
        assert all(y['seed']==x['seed'] and y['task']==x['task'] and y['complete'] and y['channel']==5 for y,x in zip(pi,xx))
        def stats(rr):
            return dict(passed=sum(v['success']for v in rr),steps=sum(v['steps']for v in rr),worker_s=sum(v['wall']for v in rr),
                med_worker_s=med(v['wall']for v in rr),med_steps=med(v['steps']for v in rr))
        return dict(pi=stats(pi),x=stats(xx),both=sum(u['success'] and v['success']for u,v in zip(pi,xx)),
            xonly=[v['seed'] for u,v in zip(pi,xx)if not u['success'] and v['success']],
            pionly=[u['seed'] for u,v in zip(pi,xx)if u['success'] and not v['success']])
    report['vs_pi_reactive']=vs_pi(range(240))
    for i,r in enumerate(reports):r['vs_pi_reactive']=vs_pi(range(48*i,48*i+48))
    for step,mode in [(10500,'reference'),(30000,'mid'),(50000,'final')]:
        ff=read(P/f'isolated-fields/{step}-{mode}/summary.json')
        report['fields'][step]=ff['groups']['all']
        report['follow'][step]=follow(E/'follow' if step==50000 else P/f'follow-progress/{step}',ff['ckpt_sha256'])
        if step==50000:assert ff['ckpt_sha256']==rev
    report['style_proxy']=read(P/'style-first/50000/done.json')['groups']
    stats=read(P/'run/done.json')
    deck=read(P/'prepared50.json')
    assert stats['step']==50000 and deck['windows']==12800000 and deck['draws']==stats['draws']
    hist=stats['history']
    report['train']={k:hist[k]for k in ['250','10500','30000','45000','48500','50000']}
    report['best_by_recorded_loss']=min(hist,key=hist.get)
    report['last_update']=json.loads((P/'run/train.jsonl').read_text().splitlines()[-1])
    report['capacity']=read(E/'lanes.json')
    report['waves']=[]
    for v in sorted((F/'reactive').glob('clients-*'),key=lambda x:x.name[-19:]):
        a=read(v/'current.json') if (v/'current.json').is_file()else None
        if not a:continue
        rises=[json.loads(x) for x in (v/'resources.jsonl').read_text().splitlines()if x.endswith('}')]
        report['waves'].append(dict(task=a['task'],lanes=a['lanes'],done=a['done'],target=a['target'],elapsed=a['elapsed'],failures=a['failures'],
            peak_mib=[max(row['gpu'][i][1] for row in rises)for i in range(2)]))
    return report
if __name__=='__main__':
    doc=main()
    print(json.dumps(doc,allow_nan=False))
