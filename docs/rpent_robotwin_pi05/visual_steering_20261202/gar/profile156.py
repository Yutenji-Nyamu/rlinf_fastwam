"""Profile slow CPU proposal paths using real archived observations and actions."""
import json,sys,time,io,os,contextlib,cProfile,pstats
from pathlib import Path
from switch155 import G,M,S,read,write
D=G/'eval155ext'
OUT=M/'profile156'
def jobs():
    rows=read(M/'time155v-44000.json')
    found=set()
    items=[]
    for why,who in [('low_slip','review'),('empty_grip','review'),('wide','review'),('reclose','review'),('low_slip','regrasp'),('clear','continue')]:
        choices=[(r[7],r[0],r[1],r[3])for r in rows if r[6]==why and r[5]==who and 100<=r[3]<550 and r[7]>0]
        selected=0
        for sec,k,seed,t in sorted(choices,reverse=True):
            if seed in found:continue
            found.add(seed)
            items.append((44000,k,seed,t,why))
            selected+=1
            if selected==2:break
    return items

def worker(script,fn,n):
    import runmaterial147 as host
    from concurrent.futures import ThreadPoolExecutor
    host.env['PYTHONPATH']=str(D)+':'+host.env['PYTHONPATH']
    with ThreadPoolExecutor(n)as pool:
        rc=list(pool.map(lambda i:host.call(script,str(i),str(n)),range(n)))
        if any(rc):raise RuntimeError(rc)
    fn()
def get(k,seed,t,step):
    import numpy as np
    root=S/f'runtime-global_step_{step}'
    folder=Path(next(e['out']for e in read(root/'plan.json')['entries'] if e['budget']==k))/f'seed-{seed}'
    item=next(json.loads(s)for s in (folder/'reaction.jsonl').read_bytes().splitlines() if json.loads(s)['start']==t)
    assert item['decision'].get('first',t)==t
    with np.load(folder/'executed142.npz')as z:
        past=z['issued14'][:t].astype(float)
        xyz=np.r_[z['object_xyz'][t-1],z['drawer_xyz'][t-1]] if t else np.asarray(read(folder/'initial.json')['xyz']).ravel()
    f=folder/f'proposal-{t:04d}.npy'
    if f.exists():q=np.load(f).astype(float)
    else:
        with np.load(folder/f'input-{t:04d}.npz')as z:q=z['actions'].astype(float)
    return past,xyz,q[:700-t],item
def profile(sim,step,k,seed,t,why):
    import reactive142 as r
    import route141_replay as rep,inspect
    old=rep.recover
    past,xyz,q,item=get(k,seed,t,step)
    player=r.Preview(sim,seed)
    actual=player.restore
    traces=[]
    def restore(cmds):
        tic=time.monotonic()
        a=actual(cmds)
        traces.append(['restore',len(cmds),round(time.monotonic()-tic,4)])
        return a
    def recover(*args):
        tic=time.monotonic()
        a=old(*args)
        traces.append([args[-2],a.get('stop','none'),round(time.monotonic()-tic,4)])
        return a
    rep.recover=recover;player.restore=restore
    prof=cProfile.Profile()
    start=time.monotonic()
    prof.enable()
    try:out=player.plan(past,xyz,q)
    finally:prof.disable();rep.recover=old
    elapsed=time.monotonic()-start
    line=io.StringIO()
    table=pstats.Stats(prof,stream=line).strip_dirs()
    table.sort_stats('cumulative').print_stats(36);table.sort_stats('tottime').print_stats(16)
    p=OUT/f'{k}-{seed}-{t}'
    p.with_suffix('.txt').write_text(line.getvalue())
    if not (OUT/'method.txt').exists():
        (OUT/'method.txt').write_text(inspect.getsource(player.ep.task.take_action))
    dec=out['decision'];a=item['decision']
    assert dec['route']==a['route'] and dec['reason']==a['reason']
    return dict(seed=seed,k=k,start=t,reason=why,timers=traces,total=round(elapsed,3),route=dec['route'])
def summarize():
    rows=[read(f)for f in sorted(OUT.glob('*.json'))]
    assert len(rows)==len(jobs())
    write(M/'profile156.json',rows)
if __name__=='__main__':
    if sys.argv[1] in ('start','check'):
        OUT.mkdir(exist_ok=True)
        print(jobs(),flush=True);worker('profile156.py',summarize,5)
    else:
        from cabinet_preview75 import api
        sim=api()
        for a in jobs()[int(sys.argv[2])::int(sys.argv[3])]:
            p=OUT/f'{a[1]}-{a[2]}-{a[3]}.json'
            if p.exists():continue
            with contextlib.redirect_stdout(io.StringIO()):v=profile(sim,*a)
            write(p,v);print(v,flush=True)
        os._exit(0)
