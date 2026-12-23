"""Balance independent simulator processes. The model, seeds, controller and card parity stay fixed."""
from pathlib import Path
import json,statistics,sys,time,os,subprocess,hashlib
M=Path(__file__).resolve().parent
S=M.parent/'style-selection152'
BASE=S/'runtime-global_step_44000'
def read(p):return json.loads(p.read_bytes())
def atomic(p,b):
    tmp=p.with_name(p.name+'.154-tmp')
    tmp.write_bytes(b);tmp.replace(p)
def groups(cfg):
    lanes=cfg['lanes']
    assert len(lanes)==8 and all(len(w)==1 for lane in lanes for w in lane)
    cards={i:n%2 for n,l in enumerate(lanes)for i, in l}
    assert len(cards)==sum(map(len,lanes))==192
    return cards
def balance(root,cfg):
    card=groups(cfg)
    prev={int(e['budget']):Path(e['out'])for e in read(BASE/'plan.json')['entries']}
    cost={}
    for i in card:
        val=0.
        for e in cfg['entries']:
            h=prev[e['budget']]/f'seed-{i}/group141.json'
            # Only wall time, never scores, actions or success.
            v=read(h)if h.is_file()else {'run':45}
            val+=max(16,min(300,v['run']))
        cost[i]=val
    work=[0.]*16;lanes=[[]for _ in work]
    for i in sorted(card,key=lambda i:(-cost[i],i)):
        dst=min(range(card[i],16,2),key=lambda j:(work[j],len(lanes[j]),j))
        lanes[dst].append([i]);work[dst]+=cost[i]+12.
    assert len(card)==sum(map(len,lanes)) and {s:n%2 for n,l in enumerate(lanes)for s, in l}==card
    return dict(cfg,lanes=lanes)
def start_companion(root):
    # Only the two already-running parent loop's future batches need the second set.
    # The 80k evaluator launches 16 through its own group.execute.
    import atexit
    if len(sys.argv)!=6 or sys.argv[1]!='worker' or Path(sys.argv[3])!=root:return
    lane=int(sys.argv[-1])
    if lane>=8:return
    if len(read(root/'plan.json')['lanes'])!=16:return
    card=5+lane%2
    assert int(sys.argv[4])==card==int(os.environ['CUDA_VISIBLE_DEVICES'])
    log=root/f'lane-{lane+8}.log'
    with log.open('xb') as out:
        child=subprocess.Popen([sys.executable,'-Bu',*sys.argv[:-1],str(lane+8)],stdout=out,stderr=out)
    def join():
        rc=child.wait()
        if rc!=0:
            print('partner exited',lane+8,rc,flush=True)
            os._exit(1)
    atexit.register(join)
def apply(root):
    cfg=read(root/'plan.json')
    if len(cfg['lanes'])==16:return
    assert root.name in ('runtime-global_step_50000','runtime-global_step_45000')
    assert Path(cfg['model']).parents[1].name=='gar152-one'
    assert [e['budget'] for e in cfg['entries']]==[5,6,7,8]
    assert not list(root.glob('lane-*.log'))
    opt=balance(root,cfg)
    ep=root/'k5/episode119.py'
    code=ep.read_bytes()
    suffix=b"\nimport sys as _session_sys\nfrom pathlib import Path as _SessionPath\n_session_sys.path.insert(0,"+repr(str(M)).encode()+b")\nfrom lanes154 import start_companion as _start_companion\n_start_companion(_SessionPath(__file__).resolve().parents[1])\n"
    compile(code+suffix,str(ep),'exec')
    # Only this evaluator's generated, not-yet-imported episode. Save the exact preimage.
    assert b'_start_companion'not in code and not list(root.glob('lane-*.log'))
    for f in (ep,root/'plan.json'):
        with (root/(f.name+'.before154')).open('xb')as out:out.write(f.read_bytes())
    atomic(ep,code+suffix)
    assert not list(root.glob('lane-*.log'))
    atomic(root/'plan.json',json.dumps(opt).encode())
    assert read(root/'plan.json')==opt
    print('active',root.name,[len(i)for i in opt['lanes']],flush=True)
def trial():
    runs=sorted(S.glob('throughput154-*'))
    base=next(p for p in runs if (p/'width16/verified.json').is_file()and(p/'width8/verified.json').is_file())
    results={}
    markers=read_marker=(M/'process154.py.log').read_text().splitlines()
    timeline=[float(s.split()[1])for s in markers if s.startswith(('16 ','8 '))][-4:]
    raw=[json.loads(s) for s in (base/'host.jsonl').read_text().splitlines()]
    for n,width in enumerate([16,8]):
        meta=read(base/f'width{width}/verified.json')
        cases=[c for r in meta['reports']for c in r['cases']]
        assert len(cases)==32 and all(c['exact'] and c['physics'] for c in cases)
        times=[s for s in raw if timeline[n*2]<=s[0]<=timeline[n*2+1]]
        record={k:meta[k] for k in ['total_s','load_s','rollout_s']}
        record.update(exact=len(cases),matched=sum(c['matched']['actions']for c in cases),
           peak_mib=[max(t[2][j][0]for t in times)for j in range(2)],
           peak_extra_host_mib=times[0][1]-min(t[1]for t in times),available_mib=min(t[1]for t in times),
           samples=len(times),median_build=[statistics.median(c['build']for c in r['cases']) for r in meta['reports']],
           median_run=[statistics.median(c['run']for c in r['cases']) for r in meta['reports']])
        results[width]=record
    assert results[16]['rollout_s']<results[8]['rollout_s'] and results[16]['total_s']<results[8]['total_s']
    assert max(results[16]['peak_mib'])<75000
    print(results,flush=True)
    (M/'benchmark154.json').write_text(json.dumps(results))
    for number in (11,4):
        cfg=read(BASE/'plan.json')
        cfg['entries']=cfg['entries'][:number]
        opt=balance(BASE,cfg)
        print('dry',number,[len(i)for i in opt['lanes']])
    return results
