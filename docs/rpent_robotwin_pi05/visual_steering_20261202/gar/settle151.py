"""Same control tape, verify official stopping point, then integrate 200 settling ticks."""
from retime151 import *
def play(sim,seed,q,spans):
    ep=sim['restore'](seed);task=ep.task
    samples={}
    watch={e:k for k,(s,e) in spans.items() if k in ('close','grab','pull','lift','place')}
    def delta():
        x=sim['points'](task).ravel()
        return ((x[:3]-x[3:])*1000).round(3).tolist()
    for n,a in enumerate(q,1):
        task.take_action(a.copy(),action_type='qpos')
        if n in watch:samples[watch[n]]=delta()
        if task.eval_success:break
    win=bool(task.eval_success)
    start=delta()
    for _ in range(200):task.scene.step()
    ok=bool(task.check_success())
    out=[n,win,ok,start,delta()]
    if seed==426 or not win or not ok:out.append(samples)
    return out
if __name__=='__main__':
    from cabinet_preview75 import api
    sim=api();data=np.load(H/'retimeinput151.npz')
    info=json.loads((H.parent/'train149a/mix143.json').read_bytes())['all']
    pairs=json.loads((H/'paired136.json').read_bytes())['rows']
    for row in pairs[::-1][int(sys.argv[2])::int(sys.argv[3])]:
        i=row['episode'];seed=row['seed'];out={'episode':i,'seed':seed}
        for name,f,style in [('retime',1.,'original'),('retime',1.,'fast'),('retime',1.,'careful'),('boost',30/17,'fast'),('boost',30/17,'careful')]:
            a,s=remap(data[str(i)],info[i]['events'],style,f)
            with contextlib.redirect_stdout(io.StringIO()):r=play(sim,seed,a,s)
            ref=json.loads((H/f'{name}151-{i}.json').read_bytes())[style]
            assert ref['success']==r[1] and ref['steps']==r[0],(i,style,r)
            out[style+('_strong'if f>1 else '')]=r
            gc.collect()
        (H/f'settled151-{i}.json').write_text(json.dumps(out))
        print(i,seed,[x[1:3]for x in list(out.values())[2:]],flush=True)
    os._exit(0)
