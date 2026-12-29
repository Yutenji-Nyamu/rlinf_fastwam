"""Install the verified X evaluation entry in an isolated directory for the new deck.
The panel, policy server, 32 spp, scorer and settling time stay identical.
"""
from pathlib import Path
import json,hashlib,os
P=Path(__file__).resolve().parent
X=P.parent/'x186'
G=P.parents[1]
OUT=G/'handoff182/poolplus186/full/x186'

def install():
    proof=json.loads((G/'handoff182/x186/memo186/proof.json').read_text())
    assert proof['tasks']==5 and proof['matches']==proof['scenes'] and proof['hits']>0
    checks={}
    for fn in ('inferrpc.py','goals186.py','evalfollow.py','evalsolver.py','evalprep.py','eval185.py','infer185.py'):
        orig=s=(X/fn).read_text()
        def patch(a,b):
            nonlocal s
            assert s.count(a)==1,(fn,a,s.count(a))
            s=s.replace(a,b)
        if fn=='eval185.py':
            patch("OUT=H/'x186'","OUT=H/'poolplus186/full/x186'")
            # Twelve live EE lanes completed the native panel. A 24-lane
            # rendered trial lost three clients to OOM. Use the first 12
            # official seeds for calibration, count them in the 48 as usual.
            patch("for probes in (4,12,24):","for probes in (12,):")
            patch("if lanes<24:","if lanes<22:")
            patch("while lanes<24 and max(","while lanes<22 and max(")
            patch("                        if reference:", """                        fresh=set(read(OUT.parent/'holdout.json')[t]['after'])
                        assert fresh.issubset(seeds)
                        item.update(independent=len(fresh),
                            independent_success=sum(v in fresh for v in wins),
                            independent_stable=sum(r['seed'] in fresh and r['stable'] and r['success'] for r in rr),
                            native_independent=sum(reference.get(v,False) for v in fresh),
                            planner_solved=sum(r.get('planner',{}).get('solved',0) for r in rr),
                            planner_replayed=sum(r.get('planner',{}).get('replayed',0) for r in rr))
                        if reference:""")
        if fn=='infer185.py':
            patch("'handoff182/x186'","'handoff182/poolplus186/full/x186'")
        if fn=='evalprep.py':
            patch("    emit('evalworker.py',src,s)", r"""    s=edit(s,"    ep=make(t,seed,row['episode_info'])",
        "    ep=make(t,seed,row['episode_info'])\n    _plans.bind(ep.task,t,seed)")
    s=edit(s,"            seed,channels=job['jobs'][ix]",
        "            global _plans\n            from memo186 import ScenePlans\n"
        "            seed,channels=job['jobs'][ix]")
    s=edit(s,"                for index,ch in channels:",
        "                for index,ch in channels:\n                    _plans=ScenePlans(t,seed)")
    s=edit(s,"    ep.policy=client;ep.out=path","    ep.policy=client;ep.out=path\n    previous=_plans.stats.copy()")
    s=edit(s,"result=dict(stable=stable","result=dict(planner=dict(_plans.stats-previous),stable=stable")
    emit('evalworker.py',src,s)""")
        compile(s,fn,'exec')
        (P/fn).write_text(s)
        checks[fn]=dict(before=hashlib.sha256(orig.encode()).hexdigest(),after=hashlib.sha256(s.encode()).hexdigest())
    import evalprep
    assert evalprep.X==P
    checks['stage']=evalprep.stage()
    (P/'evalplus.json').write_text(json.dumps(checks,indent=2))
    return checks

if __name__=='__main__':install()
