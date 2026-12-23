"""Replay the production Preview.plan with unchanged proposals, including all private recovery branches."""
from pathlib import Path
import hashlib,sys,os,time,contextlib,io,json,statistics as st
from profile156 import D,G,M,read,write,get,jobs,worker
OUT=M/'pairs156c'
def samples():
    chosen=jobs()
    # Short controls and positive interventions from a separate checkpoint.
    fol=G/'style-selection152/runtime-global_step_45000'
    targets={'clear':4,'place':3,'release':2,'regrasp':2,'prevent':2,'reopen':2}
    used=set()
    for e in read(fol/'plan.json')['entries']:
        root=Path(e['out'])
        for d in sorted(root.glob('seed-*')):
            if not any(targets.values()):return chosen
            for line in (d/'reaction.jsonl').read_bytes().splitlines():
                r=json.loads(line);t=r['start'];a=r['decision'];s=r['seed']
                if s in used or t>260 or a.get('first',t)!=t:continue
                label=a['route'] if a['route']!='continue' else 'clear'
                if label=='clear' and t not in (0,50,200):continue
                if not targets.get(label,0) or a['reason']in ('fresh_after_clear','not_lifted'):continue
                targets[label]-=1;used.add(s)
                chosen.append((45000,e['budget'],s,t,a['reason']))
    return chosen
def key(a):return '-'.join(map(str,a[:4]))
def one(sim,cls,seed,past,xyz,q):
    import numpy as np
    from hashlib import sha256
    h=sha256();ticks=0;n=0;copies=0
    def restore(i):
        nonlocal copies
        copies+=1
        ep=sim['restore'](i)
        t=ep.task
        native=t.take_action
        def go(a,*args,**kw):
            nonlocal n
            res=native(a,*args,**kw)
            n+=1
            h.update(a.tobytes());h.update(sim['points'](t).tobytes());h.update(bytes([bool(t.eval_success)]))
            h.update(t.object.get_pose().q.tobytes())
            for ent in (t.robot.left_entity,t.robot.right_entity):
                h.update(ent.get_qpos().tobytes());h.update(ent.get_qvel().tobytes())
            return res
        t.take_action=go
        orig=t.check_success
        def score():
            nonlocal ticks
            ticks+=1
            return orig()
        t.check_success=score
        return ep
    start=time.monotonic()
    player=cls(dict(sim,restore=restore),seed)
    result=player.plan(past,xyz,q)
    elapsed=time.monotonic()-start
    h.update(np.asarray(player.history).tobytes())
    serialized=json.dumps(result,default=lambda x:x.item(),sort_keys=True)
    h.update(serialized.encode())
    cache=getattr(player,'planner156',None)
    return dict(digest=h.hexdigest(),route=result['decision']['route'],reason=result['decision']['reason'],n=n,
        copies=copies,elapsed=round(elapsed,4),hit=cache.hits if cache else 0,calls=cache.calls if cache else 0,
        bytes=cache.bytes if cache else 0)

def audit():
    rows=[read(OUT/(key(a)+'.json'))for a in read(OUT/'items.json')]
    assert all(r['match']for r in rows)
    result=dict(n=len(rows),matched=sum(r['match']for r in rows),steps=sum(r['n']for r in rows),
                native=round(sum(r['native']for r in rows),2),optimized=round(sum(r['fast']for r in rows),2),
                ratio=round(st.median(r['fast']/r['native']for r in rows),4),rows=rows)
    print({k:v for k,v in result.items() if k!='rows'})
    write(M/'paired156.json',result)
if __name__=='__main__':
    if sys.argv[1] in ('start','check'):
        OUT.mkdir(exist_ok=True)
        if not (OUT/'items.json').exists():write(OUT/'items.json',samples())
        print('tests',len(read(OUT/'items.json')),flush=True)
        worker('pairs156.py',audit,12)
    else:
        sys.path.insert(0,str(D))
        from cabinet_preview75 import api
        import reactive142 as ref,fast156,gc
        assert Path(ref.__file__).parent==D
        scope=dict(vars(ref));exec(compile(fast156.patch(Path(ref.__file__).read_text()),'variant','exec'),scope)
        sim=api()
        with contextlib.redirect_stdout(io.StringIO()):
            sim['restore'](65)
        for i,a in enumerate(read(OUT/'items.json')):
            if i%int(sys.argv[3])!=int(sys.argv[2]):continue
            p=OUT/(key(a)+'.json')
            if p.is_file():continue
            step,k,s,t,alarm=a
            inputs=get(k,s,t,step)
            out={}
            for name,engine in [('native',ref.Preview),('fast',scope['Preview'])][::1-2*(i%2)]:
                gc.collect()
                with contextlib.redirect_stdout(io.StringIO()):
                    out[name]=one(sim,engine,s,*inputs[:3])
            r=out['fast'];v=out['native'];d=inputs[-1]['decision']
            match=(r['digest']==v['digest'] and r['n']==v['n'] and (r['route'],r['reason'])==(d['route'],d['reason']))
            z=dict(case=a,n=r['n'],route=r['route'],match=match,native=v['elapsed'],fast=r['elapsed'],hits=r['hit'],calls=r['calls'],cache=r['bytes'],copies=r['copies'])
            print(z,flush=True)
            if not match:
                write(p.with_suffix('.diff'),out)
                raise ValueError('trajectory mismatch')
            write(p,z)
        os._exit(0)
