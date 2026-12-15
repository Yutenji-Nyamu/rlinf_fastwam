"""Run blind camera-gain checks and a five-scene evaluation reuse trial."""
from sim_bench61 import *
def check(root):
    out=root/'lighting/cabinet'
    env=s.environment(6)
    env['PYTHONPATH']+=os.pathsep+str(s.B/'ops')
    s.bound([s.setting('--pi05-python'),'-Bu',here/'sim_twin_rt.py','predict',out],env,s.B/'rpent',out/'predict.log',440,6)
    d=root/'lighting/dojo'
    with np.load(d/'spatial/worker/spatial-lod.npz') as z:
        frames=dict(z)
    for cam in ('head','left','right'):
        frames[cam+'_baked']=frames[cam+'_paint']
        frames[cam+'_tint']=frames[cam+'_clean']
    np.savez(d/'spatial/worker/spatial-lod.npz',**frames)
    s.dojo_policy(6,d,'refine')

def evalgroup(root):
    p=root/'same-asset'
    p.mkdir()
    env=s.environment(5)
    env['PYTHONPATH']+=os.pathsep+str(s.B/'ops')
    env.update(SIM_BENCH_TRACE='1',SIM_TWIN_TASK='put_object_cabinet',SIM_PAIR_TE='1')
    t=time.monotonic()
    s.bound([s.AP,'-Bu',here/'sim_bench61.py',p,'display'],env,s.B/'rpent',p/'te.log',800,5)
    wall=time.monotonic()-t
    raw=s.read(p/'lane-0.json')
    ref={}
    for f in (root.parent/'accel60/TE/ref').glob('*/case/lane-0.json'):
        ref.update({r['seed']:r for r in s.read(f)['episodes']})
    matches={}
    for item in raw['episodes']:
        gold=ref[item['seed']]
        matches[item['seed']]=[k for k in ('actions','rgb','scores','state','steps','physics_ticks') if item[k]==gold[k]]
    s.save(p/'report.json',dict(total=wall,setup=raw["setup_seconds"],episode=raw["seconds"],matches=matches))
if __name__=='__main__':
    root=Path(sys.argv[1])
    with ThreadPoolExecutor(2)as pool:
        jobs=[pool.submit(f,root) for f in (check,evalgroup)]
        for j in jobs:
            try:j.result()
            except Exception:traceback.print_exc()
    if (root/'src/sim_final61.py').exists():
        subprocess.run([sys.executable,'-Bu',root/'src/sim_final61.py',root],check=True)
