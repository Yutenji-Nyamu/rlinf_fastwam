"""Take one early snapshot and one audited snapshot for each complete checkpoint."""
import time,sys,json,statistics as st
from pathlib import Path
m=Path(__file__).resolve().parent
g=m.parent
S=g/'style-selection152'
def read(x):return json.loads(x.read_bytes())
def lines(f):
    if f.exists():
        for s in f.read_bytes().splitlines():
            try:yield json.loads(s)
            except ValueError:continue
def scan(step):
    v=S/f'runtime-global_step_{step}';seen=set();z=[];groups={}
    for k,o in read(v/'styles.json').items():
        r=S/'rollouts'/o['label']/'formal/A'
        cases=[read(x)for x in r.glob('seed-*/group141.json')]
        seen.update(x['lane']for x in cases)
        groups[k]=dict(n=len(cases),build=round(st.median([x['build']for x in cases]or[0]),2),
                       execution=round(st.median([x['run']for x in cases]or[0]),2))
        for f in r.glob('batches-g*.jsonl'):
            for h in lines(f):
                if h['requests']:
                    a=h['requests'][0]['gar_audit']
                    z.append([a['network_rows'],a.get('shadow4',False),a.get('width_match')is False,len(h['requests'])])
    te=[x for x in lines(m/'formal-resource154.jsonl')if x[0]==step]
    plan=read(v/'plan.json')
    res=dict(elapsed_s=int(time.time()-(v/'plan.json').stat().st_mtime),procs=len(list(v.glob('lane-*.log'))),
        lane_ids=sorted(seen),n_per_lane=[len(y)for y in plan['lanes']],groups=groups,
        batches=len(z),rows4=sum(a[0]==4 for a in z),shadows=sum(a[1]for a in z),
        mismatch=sum(a[2]for a in z),solo=sum(a[3]==1 for a in z),samples=len(te))
    if te:res.update(peak_gpu_mib=[max(row[i][0] for row in te) for i in [3,4]],
                       change_available_mib=te[0][2]-min(row[2]for row in te))
    if (v/'verified.json').exists():
        x=read(v/'verified.json')
        res.update({k:x[k] for k in ('load_s','rollout_s','total_s')})
        res['episodes_per_hour']=round(sum(r['n'] for r in groups.values())*3600/x['total_s'],2)
    return res
def record(label):
    stats={'at':time.strftime('%Y-%m-%d %H:%M:%S %z'),'queue':read(g/'handoff154/queued.json'),'ready':read(g/'handoff154/ready.json')}
    for step in (44000,50000,45000):
        if (S/f'runtime-global_step_{step}/styles.json').is_file():stats[str(step)]=scan(step)
    (m/(label+'.json')).write_text(json.dumps(stats,indent=1))
    print(label,{k:sum(v['n'] for v in r['groups'].values()) for k,r in stats.items()if k.isnumeric()},flush=True)
if __name__=='__main__':
    record('formal154')
    if sys.argv[1]=='start':
        for step in (50000,45000):
            for _ in range(1080):
                if (S/f'runtime-global_step_{step}/measured152.json').exists():
                    record(f'audit154-{step}')
                    break
                time.sleep(30)
            else:break
