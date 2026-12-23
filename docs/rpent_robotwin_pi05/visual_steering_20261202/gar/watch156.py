"""Read-only, completed groups only. No dependency from training, scoring or the GPU queue."""
import json,sys,time,statistics as st
from collections import Counter
from pathlib import Path
from switch155 import G,M,W,S,read,write

def measure(root,tag):
    plan=read(root/'plan.json')
    done=root/'verified.json'
    summary=read(done)
    n=len(plan['entries'])
    job=root.name.split('_')[-1]
    sec=summary['total_s']
    if tag=='original':
        sec=read(M/'complete155.json')[job]['timing']['total']
    total=0;timing=0.;build=0.;review=0.;runcost=0.;attempts=Counter()
    good=[];bad=[];wins=[];per_lane=Counter()
    seeds={s for lane in plan['lanes']for s, in lane}
    assert len(seeds)==192
    for e in plan['entries']:
        dst=Path(e['out']);score=0
        for seed in seeds:
            d=dst/f'seed-{seed}'
            hit=read(d/'result.json')['native_success']
            score+=int(hit)
            t=read(d/'group141.json')
            per_lane[t.get('lane',-1)]+=t['run']+t['build']
            runcost+=t['run'];build+=t['build']
            (good if hit else bad).append(t['run'])
            prev=''
            for line in (d/'reaction.jsonl').read_bytes().splitlines():
                r=json.loads(line);a=r['decision'];key=a['route']
                own=a.get('first',r['start'])==r['start']
                dt=float(a.get('cpu_s',0))if own else 0.
                timing+=dt
                if prev==key=='review':review+=dt
                prev=key;total+=1
                if own and a.get('reason')=='preview_error':attempts['preview_error']+=1
                for alt in r['attempts']:
                    if alt['mode']!='guided':continue
                    attempts['guided']+=1
                    ok=alt.get('why')=='accept'
                    attempts['accepted']+=int(ok)
                    if alt.get('skipped_physics'):attempts['skipped_jaw']+=1
                    if a.get('blocked_route',key)in ('prevent','regrasp')and alt['metrics'].get('open12',1)<.8:
                        attempts['would_skip_jaw']+=1
                        attempts['would_skip_accepted']+=int(ok)
        wins.append([e['budget'],score])
    out=dict(cohort=tag,step=int(job),groups=n,per192_s=round(sec/n,2),total_s=sec,
             results=wins,failed=len(bad),decision_rows=total,candidates=attempts,
             run_worker_s=round(runcost,1),build_worker_s=round(build,1),decision_worker_s=round(timing,1),
             repeated_review_s=round(review,1),decision_pct=round(timing/runcost*100,2),
             failed_run_pct=round(sum(bad)/runcost*100,2),
             median_success_s=round(st.median(good),2)if good else None,
             median_fail_s=round(st.median(bad),2)if bad else None)
    if tag!='original':
        from dispatch155 import verify
        out['transferred']=verify(root,plan)
        out['lane_span_s']=round(max(per_lane.values())-min(per_lane.values()),1)
        log=W/(tag+'.jsonl')
        end=done.stat().st_mtime
        points=[]
        if log.exists():
            with log.open()as fp:
                for line in fp:
                    if not line.endswith('\n'):continue
                    x=json.loads(line)
                    if end-sec<=x[0]<=end:points.append(x)
        if points:
            out.update(samples=len(points),min_host_free_gib=round(min(x[1] for x in points)/1024,2),
                gpu_peak_gib=[round(max(x[i][0]for x in points)/1024,2)for i in (2,3)],
                gpu_util=[round(st.mean(x[i][1]for x in points),1)for i in (2,3)])
    return out

if __name__=='__main__':
    base={k:measure(S/('runtime-global_step_'+k),'original')for k in ('44000','45000','50000')}
    write(M/'baseline156.json',base);print(base,flush=True)
    if sys.argv[1]=='start':
        done={}
        target=M/'watch156.json'
        start=time.time()
        while time.time()-start<36*3600:
            errors={}
            for tag,sub in [('extended','extension154'),('careful','careful155')]:
                for marker in (S/sub).glob('runtime-global_step_*/verified.json'):
                    name=tag+'-'+marker.parent.name
                    if name in done:continue
                    try:done[name]=measure(marker.parent,tag)
                    except Exception as exc:errors[name]=type(exc).__name__+' '+str(exc)[:100]
            total=sum(x['groups']for x in done.values())
            state='complete'if total==22 else 'watching'
            write(target,dict(updated=time.strftime('%F %T'),groups=total,records=done,errors=errors,state=state))
            if state=='complete':break
            time.sleep(60)
        else:write(target,dict(state='timeout',groups=total,records=done,errors=errors))
