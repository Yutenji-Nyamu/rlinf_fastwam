"""Dedicated two-card switch, paired trials and resumption at verified episode boundaries."""
from pathlib import Path
import os,sys,time,json,statistics as st,subprocess,threading,shutil,hashlib
M=Path(__file__).resolve().parent
G=M.parent
B=G.parents[2]
S=G/'style-selection152'
D=G/'eval152'
W=G/'handoff155'
BASE=S/'runtime-global_step_44000'
NOW=S/'runtime-global_step_45000'
TEST=S/'throughput155'
OPS=B/'ops'
def read(p):return json.loads(p.read_bytes())
def write(p,obj):
    temp=p.with_name(p.name+'.155tmp')
    temp.write_text(obj if isinstance(obj,str) else json.dumps(obj,sort_keys=True))
    temp.replace(p)
def log(*args):print(time.strftime('%T'),*args,flush=True)
def sample():
    s=subprocess.check_output(['nvidia-smi','-i','5,6','--query-gpu=memory.used,utilization.gpu,power.draw','--format=csv,noheader,nounits'],text=True,timeout=8)
    return [time.time(),int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])//1024, *[[float(v) for v in row.split(',')]for row in s.strip().splitlines()]]
def monitor(name):
    def record():
        with (W/(name+'.jsonl')).open('a') as out:
            while True:
                try:print(json.dumps(sample()),file=out,flush=True)
                except Exception as e:log('telemetry',str(e)[:100])
                time.sleep(3)
    threading.Thread(target=record,daemon=True).start()
def balance(root,cfg,width=None):
    # Same physical card and exactly the same number of scenes per lane; expensive scenes first.
    if width is None:width=read(W/'choice.json')['width']
    assert width in (16,24)
    bank={i:n%2 for n,l in enumerate(cfg['lanes'])for i, in l}
    assert len(bank)==192 and all(list(bank.values()).count(k)==96 for k in (0,1))
    old={int(e['budget']):Path(e['out']) for e in read(BASE/'plan.json')['entries']}
    cost={}
    for i in bank:
        val=0
        for e in cfg['entries']:
            if (Path(e['out'])/f'seed-{i}/group141.json').exists():continue
            h=old[e['budget']]/f'seed-{i}/group141.json'
            val+=max(15,min(400,read(h)['run']))+4
        cost[i]=val
    weights=[0.]*width;lanes=[[]for _ in weights]
    for i in sorted(bank,key=lambda i:(-cost[i],i)):
        pos=min((n for n in range(bank[i],width,2)if len(lanes[n])<192//width),key=lambda n:(weights[n],len(lanes[n]),n))
        weights[pos]+=cost[i]
        lanes[pos].append([i])
    assert all(len(l)==192//width for l in lanes)
    assert {i:n%2 for n,l in enumerate(lanes)for i, in l}==bank
    return dict(cfg,lanes=lanes)
def bind():
    sys.path[:0]=[str(D),str(OPS)]
    from eval142 import bind as connect
    a,group=connect(OPS)
    assert a.q.CARDS==(5,6)
    audit=a.audit_guidance
    a.audit_guidance=lambda out,bank,ch,calls:audit(out,bank,5,calls)
    return a,group
def trial(group,width):
    root=TEST/f'w{width}'
    if (W/f'bench{width}.json').exists():return read(W/f'bench{width}.json')
    root.mkdir(parents=True)
    ref=read(BASE/'plan.json')
    # 48 paired, two complete styles, all camera and action tensors checked against references.
    choices=[]
    for l in ref['lanes']:
        ok=[i for i, in l if all(read(Path(e['out'])/f'seed-{i}/result.json')['native_success'] for e in ref['entries'][:2])]
        choices.append(ok[:6])
    seeds=[l[j]for j in range(6)for l in choices]
    assert len(set(seeds))==48
    entries=[]
    for e in ref['entries'][:2]:
        k=e['budget']
        p=root/f'k{k}'
        p.mkdir()
        shutil.copyfile(BASE/f'k{k}/episode119.py',p/'episode119.py')
        out=root/'rollouts'/Path(e['out']).parents[1].name/'formal/A'
        out.mkdir(parents=True)
        entries.append(dict(e,out=str(out),ref=e['out']))
    cfg=dict(ref,entries=entries,lanes=[[[s]for s in seeds[j::width]]for j in range(width)],port=63350)
    write(root/'plan.json',cfg)
    write(root/'styles.json',read(BASE/'styles.json'))
    t=time.time()
    log('start',width,len(seeds),sample())
    group.execute(root,cfg,str(OPS))
    v=read(root/'verified.json')
    data=[c for r in v['reports']for c in r['cases']]
    assert len(data)==96 and all(c['exact'] for c in data)
    h=[json.loads(s)for s in (W/'bench.jsonl').read_text().splitlines() if json.loads(s)[0]>=t]
    stats={k:v[k] for k in ['total_s','rollout_s','load_s']}
    stats.update(cases=len(data),calls=sum(c['matched']['actions'] for c in data),
           peak_mib=[max(b[j][0]for b in h)for j in (2,3)],extra_ram_mib=h[0][1]-min(b[1]for b in h),
           available_mib=min(b[1] for b in h),samples=len(h),gpu_util=[round(st.mean(b[j][1]for b in h if b[0]>=t+v['load_s']),1)for j in (2,3)],
           median_build=[st.median(c['build']for c in r['cases'])for r in v['reports']],
           median_run=[st.median(c['run']for c in r['cases'])for r in v['reports']],
           throughput=round(96*3600/v['rollout_s'],1))
    log(width,stats)
    write(W/f'bench{width}.json',stats)
    return stats
def bench(group):
    monitor('bench')
    from timing137_gate import free_mib
    results={}
    for n in (24,16):
        for _ in range(90):
            if min(free_mib(6))>77500:break
            time.sleep(2)
        else:raise RuntimeError('device not released')
        try:results[n]=trial(group,n)
        except Exception:
            import traceback
            traceback.print_exc()
            log('rejected',n)
    win=16
    if 24 in results and max(results[24]['peak_mib'])<73500 and 16 in results:
        if results[24]['rollout_s']<results[16]['rollout_s']:win=24
    write(W/'choice.json',dict(width=win,results=results))
    log('selected',win)
def prepare(group):
    # Independent, tested worker copy. Skip an episode only after its atomic completion record.
    src=Path(group.__file__).read_text()
    needle="            k=item['budget']\n            args=SimpleNamespace"
    assert src.count(needle)==1
    src=src.replace(needle,"            if all((Path(item['out'])/f'seed-{s}/group141.json').is_file() for s in seeds):continue\n"+needle)
    src=src.replace('HERE=Path(__file__).resolve().parent',"HERE=Path(__file__).resolve().parent\nsys.path.insert(0,str(HERE.parents[1]/'native141'))")
    compile(src,'group141.py','exec')
    w=M/'worker155';w.mkdir(exist_ok=True)
    write(w/'group141.py',src)
    closure=[c.cell_contents for c in group.execute.__closure__ if callable(c.cell_contents) and c.cell_contents.__name__=='execute']
    assert len(closure)==1 and 'HERE' in closure[0].__globals__
    closure[0].__globals__['HERE']=w
    assert (NOW/'episode119.py.before154').is_file()
    return w
def segregate(root,cfg):
    # Keep interrupted working directories and the original unfiltered service logs.
    backup=W/('partial-'+str(time.time_ns()));backup.mkdir()
    for file in list(root.glob('lane-*.log'))+list(root.glob('server-*.log'))+[root/'plan.json']:
        shutil.copyfile(file,backup/file.name)
    write(root/'k5/episode119.py',(root/'episode119.py.before154').read_text())
    counts=[]
    for e in cfg['entries']:
        out=Path(e['out'])
        assert out.resolve().parent.parent.parent==S/'rollouts'
        done=set()
        b=backup/str(e['budget']);b.mkdir()
        for p in out.glob('seed-*'):
            if (p/'group141.json').is_file():
                assert (p/'review142.mp4').stat().st_size>0 and (p/'executed142.npz').exists()
                done.add(int(p.name.split('-')[1]))
            else:p.rename(b/p.name)
        counts.append(len(done))
        for file in list(out.glob('batches-g*.jsonl')):
            keep=[]
            for line in file.read_bytes().splitlines():
                try:row=json.loads(line)
                except ValueError:continue
                requests=[r for r in row['requests']if r['seed'] in done]
                if requests:
                    keep.append(json.dumps(dict(row,requests=requests)))
            file.rename(b/file.name)
            if keep:write(out/(file.stem+'-pre155.jsonl'),'\n'.join(keep)+'\n')
    log('retained',counts)
    write(backup/'kept.json',counts)
def resume(group):
    monitor('actual')
    cfg=read(NOW/'plan.json')
    specs={int(k):s for k,s in read(NOW/'styles.json').items()}
    assert list(sorted(specs))==[5,6,7,8] and Path(cfg['model']).name=='global_step_45000'
    if not (NOW/'verified.json').exists():
        prepare(group)
        opt=balance(NOW,cfg)
        segregate(NOW,cfg)
        write(NOW/'plan.json',opt)
        log('formal 45k',len(opt['lanes']))
        group.execute(NOW,opt,str(OPS))
    from metrics152 import evaluate
    write(NOW/'measured152.json',evaluate(S,specs))
    reports=read(S/'selected152.json')[:15]
    for rec in cfg['entries']:
        folder=Path(rec['out'])
        spec=specs[rec['budget']]
        for case in folder.glob('seed-*'):
            assert (case/'review142.mp4').stat().st_size and (case/'executed142.npz').exists()
            for line in (case/'chunks.jsonl').read_text().splitlines():
                r=json.loads(line)
                assert r['gar']['channel']==spec['channel'] and r['gar_audit']['style']==spec['style'] and r['gar_audit']['cfg']==spec['cfg']
        v=read(folder/'verified.json');assert v['n']==192
        reports.append(dict(spec,**v))
    assert len(reports)==19
    write(S/'selected152.json',reports)
    write(S/'overall.json',dict(groups=19,episodes=sum(r['n'] for r in reports),scores=[r['success']for r in reports]))
    prior=G/'handoff152/failed.json'
    if prior.is_file() and not (W/'interrupted152.json').exists():prior.rename(W/'interrupted152.json')
    write(G/'handoff152/finished.json',dict(time=time.time(),continued_by='155'))
    log('completed',read(S/'overall.json'))
def dry():
    a,group=bind()
    prepare(group)
    for step in (44000,45000):
        cfg=read(S/f'runtime-global_step_{step}/plan.json')
        for n in [16,24]:assert len(balance(BASE,cfg,n)['lanes'])==n
    print('dry passed',flush=True)
if __name__=='__main__':
    if sys.argv[1]=='dry':dry()
    elif sys.argv[1]=='take':
        a,group=bind()
        if not (W/'choice.json').exists():bench(group)
        resume(group)
