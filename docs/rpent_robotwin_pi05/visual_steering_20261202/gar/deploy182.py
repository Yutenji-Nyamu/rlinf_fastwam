"""Generate a new, isolated runtime from the working 100-step deployment. Leave all published runtimes in place."""
from pathlib import Path
import hashlib,json,os,sys,re,shutil
A=Path(__file__).resolve().parent
M=A.parent;G=M.parent;D=G/'eval182ext';BASE=G/'eval174ext';O=G.parents[2]/'ops'
def replace(s,pairs):
    for was,add in pairs:
        assert was in s,was
        s=s.replace(was,add)
    return s
def stage():
    D.mkdir(exist_ok=True)
    manifest={}
    for f in BASE.glob('*.py'):
        name=f.name;s=f.read_text()
        if name in ('bind174.py','eval142_policy.py'):
            s=re.sub(r'(?<!\d)100(?!\d)','160',s)
        if name=='bind174.py':
            s=replace(s,[("policy.unpack=adapt(policy.unpack,[","policy.unpack=adapt(policy.unpack,[('req[\"task\"] != \"put_object_cabinet\"','req[\"task\"] not in (\"put_object_cabinet\",\"handover_block\",\"place_can_basket\",\"place_cans_plasticbox\",\"scan_object\")'),")])
        if name=='eval142_policy.py':
            s=replace(s,[("from width152 import predict as run_network","from width182 import predict as run_network"),
                 ("    model=service.model","    service.checkpoint_sha256=os.environ['GAR182_REVISION']\n    model=service.model"),
                 ("from bind174 import install_horizon","sys.path.insert(0,str(HERE))\n        from bind174 import install_horizon")])
        if name=='route141_all_early.py':s=replace(s,[('len(r)!=101','len(r)!=161')])
        if name=='route141_all_policy.py':
            s=replace(s,[('len(r)!=101','len(r)!=161'),('len(states)==100','len(states)==160'),('len(proposal)<=100','len(proposal)<=160')])
        if name=='route141.py':
            s=replace(s,[('len(proposal)<=100','len(proposal)<=160'),('len(proposed)<=100','len(proposed)<=160')])
        if name=='pool140_index.py':s=replace(s,[("min(start+50,b)","min(start+160,b)")])
        if name=='reactive142.py':
            s=replace(s,[('        from cabinet_preview75 import api','        from vulkan182 import init_sapien\n        init_sapien()\n        from sim_cpu79 import prepare_physics\n        prepare_physics()\n        from cabinet_preview75 import api')])
            s=replace(s,[('self.proc.stdout],[],[],120)','self.proc.stdout],[],[],300)')])
            s=replace(s,[('np.zeros((100,14)','np.zeros((160,14)'),('select(events,0,n,100)','select(events,0,n,160)'),
                 ('len(self.history)==101','len(self.history)==161'),('min(100,700-t)','min(160,700-t)'),('len(q)<=100','len(q)<=160')])
        if name=='verify148.py':
            s=replace(s,[('horizon=100','horizon=160')])
            s=s[:s.index('def select(')]+'from decision182 import select\n\n'+s[s.index('class Controller(Previous)'):]
        if name=='react_eval142.py':s=replace(s,[('cut<=start+100','cut<=start+160'),('(100,14)','(160,14)')])
        if 'eval174ext' in s:s=s.replace('eval174ext','eval182ext')
        compile(s,name,'exec')
        (D/name).write_text(s)
    for name in ('width182.py','decision182.py','vulkan182.py'):
        shutil.copyfile(A/name,D/name)
    calibration=BASE/'calibration119.json'
    shutil.copyfile(calibration,D/calibration.name)
    # Only a subset of reactive drawer recoveries consult the phase clock.
    # Use the verified portable table even when the older extension omitted it.
    clock=G/'eval143/eval142clock.npz'
    assert hashlib.sha256(clock.read_bytes()).hexdigest()=='3b9a483b2fb90b37d6c879fc71b4fbc5f7ec4ad1b1e4c9cc34e02e44a4630f40'
    shutil.copyfile(clock,D/clock.name)
    for p in [*D.glob('*.py'),D/calibration.name,D/clock.name]:manifest[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
    (D/'manifest.json').write_text(json.dumps(manifest,indent=1))
    print('staged',len(manifest))
if __name__=='__main__':stage()
