"""CPU-only readout of a live 152 matrix. Never write to a rollout directory."""
from pathlib import Path
import json,time,sys,os,re,statistics as stats
import numpy as np
from metrics152 import measure,style_seeds,first_response
from collections import Counter,defaultdict
H=Path(__file__).resolve().parent
S=H.parent/'style-selection152'
def load(f):return json.loads(f.read_bytes())
def save(f,record):
    f=f.with_suffix('.json')
    f.with_suffix('.tmp').write_text(json.dumps(record,separators=(',',':'),allow_nan=False))
    f.with_suffix('.tmp').replace(f)
def lines(f):
    if f.exists():
        for b in f.read_bytes().splitlines():
            try:yield json.loads(b)
            except ValueError:continue
def one(p):
    r=load(p/'result.json')
    with np.load(p/'executed142.npz')as z:
        a,o,l,h,u,t=[z[k]for k in ('issued14','object_xyz','left_tcp_xyz','handle_xyz','right_tcp_xyz','drawer_xyz')]
        measured=measure(a,o,l,u,h)
        measured.update(drawer_mm=round(float(np.max(np.linalg.norm(t-t[0],axis=1)))*1000,1),
             move50_mm=round(float(np.max(np.linalg.norm(o[:50,:2]-o[0,:2],axis=1)))*1000,2),
             min_z_mm=round(float(o[:,2].min()-o[0,2])*1000,1),
             joint_jump=round(float(np.max(np.abs(np.diff(a[:,[0,1,2,3,4,5,7,8,9,10,11,12]],axis=0))))*180/np.pi,2))
    events=[];cpu=[];points=0
    for x in lines(p/'reaction.jsonl'):
        d=x.get('decision')or{}
        if 'cpu_s'in d:cpu.append(float(d['cpu_s']))
        points+=len(x.get('executed_goals')or[])
        if x['outcome']=='autonomous' and d.get('route')=='continue':continue
        events.append([x['start'],x.get('stop'),x['outcome'],d.get('route'),d.get('reason')])
    assert len(a)==r['steps']
    return dict(seed=int(r['seed']),ok=bool(r['native_success']),seconds=round(r['seconds'],2),calls=r['calls'],
         cpu=round(sum(cpu),2),points=points,events=events,video=int((p/'review142.mp4').stat().st_size>0),**measured)
def go(step):
    folder=S/f'runtime-global_step_{step}'
    specs={int(k):v for k,v in load(folder/'styles.json').items()}
    paths={k:S/'rollouts'/s['label']/'formal/A'for k,s in specs.items()}
    start=time.time()
    valid={k:{int(p.parent.name[5:])for p in a.glob('seed-*/result.json')if all((p.parent/f).is_file()for f in ['review142.mp4','executed142.npz','input-0000.npz'])}for k,a in paths.items()}
    common=sorted(set.intersection(*valid.values()))
    assert common
    print('matched',len(common),'totals',[len(v)for v in valid.values()],flush=True)
    rows={};batches=[];times=[];counts={}
    for k,a in paths.items():
        rows[k]={seed:one(a/f'seed-{seed}')for seed in sorted(valid[k])}
        print(k,len(rows[k]),sum(rows[k][seed]['ok'] for seed in common),flush=True)
        for f in sorted(a.glob('batches-g*.jsonl')):
            for r in lines(f):
                req=r['requests']
                if not req:continue
                b=req[0]['gar_audit'];marked=any(x['gar']['goals'] for x in req)
                batches.append((k,int(f.stem[-1]),len(req)*b['branches'],int(marked),b['network_rows'],
                       int(b.get('shadow4',False)),int(b.get('width_match') is False),round(r['seconds']*1000,4),round(r['time'],3)))
        times.extend((a/f'seed-{seed}'/'result.json').stat().st_mtime for seed in valid[k])
    first=first_response(S,specs,common)
    result=dict(time=int(start),step=step,complete=common,seen=sorted(style_seeds()),sizes={k:len(v)for k,v in rows.items()},
        rows=rows,first=first,batches=batches,first_done=min(times),last_done=max(times))
    save(H/f'read153-{step}.json',result)
    print('ok',len(batches),'batches',round(time.time()-start,2),flush=True)
if __name__=='__main__':
    go(44000 if sys.argv[1]=='check' else int(sys.argv[1]))
