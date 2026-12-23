"""Compare the existing two-condition, 48-scene trial using both new live paths."""
from switch155 import *
import dispatch155,inspect
D=G/'eval155ext'
TEST=S/'throughput157'
H=G/'handoff157'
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
    assert width==24
    root.mkdir(parents=True,exist_ok=True)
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
        p.mkdir(exist_ok=True)
        source=(BASE/f'k{k}/episode119.py').read_text()
        assert str(G/'eval152') in source
        write(p/'episode119.py',source.replace(str(G/'eval152'),str(D)))
        out=root/'rollouts'/Path(e['out']).parents[1].name/'formal/A'
        out.mkdir(parents=True,exist_ok=True)
        entries.append(dict(e,out=str(out),ref=e['out']))
    cfg=dict(ref,entries=entries,lanes=[[[s]for s in seeds[j::width]]for j in range(width)],port=63350)
    write(root/'plan.json',cfg)
    write(root/'styles.json',read(BASE/'styles.json'))
    assert cfg['lanes']==read(S/'throughput155/w24/plan.json')['lanes']
    if sys.argv[1]=='dry':return
    monitor('test157')
    t=time.time()
    log('start',width,len(seeds),sample())
    group.execute(root,cfg,str(OPS))
    v=read(root/'verified.json')
    data=[c for r in v['reports']for c in r['cases']]
    assert len(data)==96 and all(c['exact'] for c in data)
    h=[json.loads(s)for s in (W/'test157.jsonl').read_text().splitlines() if json.loads(s)[0]>=t]
    stats={k:v[k] for k in ['total_s','rollout_s','load_s']}
    stats.update(cases=len(data),calls=sum(c['matched']['actions'] for c in data),
           peak_mib=[max(b[j][0]for b in h)for j in (2,3)],extra_ram_mib=h[0][1]-min(b[1]for b in h),
           available_mib=min(b[1] for b in h),samples=len(h),gpu_util=[round(st.mean(b[j][1]for b in h if b[0]>=t+v['load_s']),1)for j in (2,3)],
           median_build=[st.median(c['build']for c in r['cases'])for r in v['reports']],
           median_run=[st.median(c['run']for c in r['cases'])for r in v['reports']],
           throughput=round(96*3600/v['rollout_s'],1))
    log(width,stats)
    stats['moved']=dispatch155.verify(root,cfg)
    write(H/'trial.json',stats)
    return stats

if __name__=='__main__':
    H.mkdir(exist_ok=True)
    # The trial has 48 rather than 192 scenes. Keep the actual 24-process worker implementation.
    for name in ('setup','verify'):
        s=inspect.getsource(getattr(dispatch155,name)).replace('==192','==48').replace('==96','==24').replace('len(l)==8','len(l)==2')
        exec(s,vars(dispatch155))
    a,group=bind()
    assert Path(sys.modules['eval142'].__file__).parent==D
    trial(group,24)
    if sys.argv[1]=='dry':
        p=TEST/'w24'
        plan=read(p/'plan.json')
        dispatch155.setup(p,plan)
        for i in range(24):list(dispatch155.assign(p,5+i%2,i,plan))
        dispatch155.verify(p,plan)
        print('48x2 prepared',flush=True)
