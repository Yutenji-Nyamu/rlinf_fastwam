"""Compare native RPent decisions and 100k GAR on completed identical task/seed pairs.
Emit aggregate costs separately from per-case diagnostic results. No external calls.
"""
import fcntl,json,os,sys,time
import budget191 as b
D=b.T/'pure188'
def row(z,joint):
    t,s=z['t'],z['s']
    v=b.read(D/f'{t}-{s}/result.json')
    assert v['t']==t and v['s']==s and v['steps']<=z['limit']
    assert v['success'] or v['steps']==z['limit']
    h=v['history']
    assert v['calls']==len(h) and h[-1]['steps']==v['steps']
    step=0; first=None;look=0;failed=0
    for i,r in enumerate(h,1):
        assert r['steps']>=step
        if r['steps']==step:
            if r['receipt']['tool']in ('observe_stage','sample_world_xyz'):look+=1
            else:failed+=1
        step=r['steps']
        if first is None and step>=160:first=i
    p,f,a,calls=joint[t,s][:4]
    def total(f):return round(sum(f(x)for x in h),2)
    ref=b.read(b.V/'ten-mid-gar187-five-100000'/f'{t}-{s}-pi'/'result.json')
    co160=next((j for j,e in enumerate(ref['history'],1)if e['start']+e.get('executed',0)>=160),
               ref['calls'] if ref['steps']>=160 else None)
    return dict(t=t,s=s,co160=co160,steps=step,r=int(v['success']),p=p,f=f,a=a,n=v['calls'],co=calls,
                first=first,look=look,empty=failed,tool_s=total(lambda x:x['receipt']['seconds']),
                astra_s=total(lambda x:x['stats']['seconds']),
                **{k:total(lambda x:x['stats']['usage'][k])for k in ('input_tokens','cached_input_tokens','output_tokens')})

def aggregate(rr):
    totals={k:round(sum(r[k]for r in rr),2)for k in ('p','f','a','r','co','n','look','empty','steps','astra_s','tool_s','input_tokens','cached_input_tokens','output_tokens')}
    both=[x for x in rr if x['first']is not None and x['co160']is not None]
    n=[x['first'] for x in both]
    return dict(scenes=len(rr),**totals,n160=len(n),calls160=sum(n),co160=sum(x['co160']for x in both),
                joint_only=sum(x['a']and not x['r'] for x in rr),native_only=sum(x['r']and not x['a']for x in rr))
def report():
    ref=b.read(b.T/'mid100/paired-report.json')
    assert ref['total']['count']==240
    joint={(t,s):v for t,s,*v in ref['rows']}
    bank=b.read(D/'panel.json')
    assert len(joint)==len(bank)==240 and set(joint)=={(r['t'],r['s'])for r in bank}
    old={(0,53),(1,70),(1,74),(2,41),(2,52),(3,22),(4,138),(4,490)}
    rows=[row(z,joint)for z in bank if(D/f"{z['t']}-{z['s']}/result.json").exists()]
    base=[x for x in rows if (x['t'],x['s'])in old]
    fresh=[x for x in rows if (x['t'],x['s'])not in old]
    return dict(final=len(rows)==240,historical8=aggregate(base),new=aggregate(fresh),
                tasks=[aggregate([r for r in rows if r['t']==t])for t in range(5)],all=aggregate(rows),cases=rows)
def refresh():
    x=report()
    print('old',x['historical8'])
    print('new',x['new'])
    print('complete',x['final'],'all',x['all'])
    print('tasks n,native,collab',[(y['scenes'],y['r'],y['a'])for y in x['tasks']])
    dest=b.W/'priority191'/'native-paired.json'
    x['updated']=time.time()
    temp=dest.with_suffix('.part.'+str(os.getpid()));temp.write_text(json.dumps(x));temp.replace(dest)
    return x['final']

def watch():
    folder=b.W/'priority191'
    with (folder/'compare.lock').open('a+')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        seen=-1
        while True:
            n=len(list(D.glob('*-*/result.json')))
            if n!=seen:
                if refresh():return
                seen=n
            if b.read(folder/'status.json')['label']!='native':
                refresh()
                return
            time.sleep(60)
if __name__=='__main__':
    if sys.argv[1:]==['watch']:watch()
    elif not sys.argv[1:]:refresh()
    else:raise SystemExit('expected watch or no arguments')
