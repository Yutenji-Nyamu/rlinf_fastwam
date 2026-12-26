"""Does the first proposal already succeed? Archived input, no replan and no use of future images."""
from pathlib import Path
import json,sys,os,subprocess,traceback
import numpy as np
HERE=Path(__file__).resolve().parent
M=HERE.parent
H=M.parent/'handoff174/style-selection159'
read=lambda f:json.loads(f.read_bytes())
def rows():
    for r in read(H/'matrix175.json')['records']:
        label=r['label']
        for path in sorted((H/'rollouts'/label/'formal/A').glob('seed-*/reaction.jsonl')):
            for row in map(json.loads,path.read_text().splitlines()):
                if row['outcome'] in ('prefix','regenerated'):
                    assert not (row['attempts'] and row['attempts'][0]['mode']=='fresh')
                    yield dict(model=int(label.split('-')[4]),style=r['style'],seed=row['seed'],label=label,
                               t=row['start'],stop=row['stop'] or row['start'],reason=row['decision']['reason'],
                               mode=row['outcome'],official=read(path.parent/'result.json')['native_success'])
                    break
def key(d):return str(d['model'])+'-'+d['style']+'-'+str(d['seed'])
def replay(d):
    from cabinet_preview75 import api
    s=api()
    root=H/'rollouts'/d['label']/'formal/A'/('seed-'+str(d['seed']))
    at=d['t']
    cmd=root/('proposal-%04d.npy'%at)
    assert cmd.is_file() or d['mode']=='prefix'
    with np.load(root/('input-%04d.npz'%at)) as a:plan=np.load(cmd) if cmd.is_file() else a['actions']
    with np.load(root/'executed142.npz') as a:
        tape=a['issued14']
        ref=a['qpos_target14']
        obj=a['object_xyz']
    assert plan.shape==(100,14)
    cut=d['stop']-at
    assert np.array_equal(tape[at:at+cut],plan[:cut])
    ep=s['restore'](d['seed']); task=ep.task
    err=0.; xyz=[s['points'](task)[0].copy()];passed=None
    for i,a in enumerate(np.concatenate([tape[:at],plan])):
        task.take_action(a.astype(float),action_type='qpos')
        xyz.append(s['points'](task)[0].copy())
        if i<at+cut:
            state=ep.env._robot_state(ep.sub)
            err=max(err,float(abs(state['qpos_target14']-ref[i]).max()),float(abs(xyz[-1]-obj[i]).max()))
        if task.eval_success:
            passed=i+1
            break
    assert err<1e-5,err
    for _ in range(200):task.scene.step()
    held=bool(task.check_success())
    xyz=np.array(xyz)
    def first(mask):
        s=np.flatnonzero(mask)
        return int(s[0]+at)if len(s)else None
    disp=np.linalg.norm(xyz[at:,:2]-xyz[at,:2],axis=1)
    result={k:v for k,v in d.items() if k!='label'}
    result.update(first_success=passed,settled=held,max_error=err,
            drop=first(xyz[at:,2]<xyz[0,2]-.05),move60=first(disp>=.06),rise50=first(xyz[at:,2]>xyz[0,2]+.05))
    (HERE/'evidence'/(key(d)+'.json')).write_text(json.dumps(result))
def batch():
    os.nice(14)
    from concurrent.futures import ThreadPoolExecutor
    sys.path.insert(0,str(M))
    import runmaterial147 as host
    assert host.env['CUDA_VISIBLE_DEVICES']=='' and host.env['VK_DRIVER_FILES']=='/dev/null'
    out=HERE/'evidence'
    out.mkdir(exist_ok=True)
    trials=sorted(rows(),key=lambda d:(d['model']!=90000,d['t']<150))
    assert len(trials)==len(set(map(key,trials)))==133
    def run(d):
        if (out/(key(d)+'.json')).exists():return 0
        with (out/(key(d)+'.log')).open('w') as f:
            rc=subprocess.call([host.AP,'-Bu',__file__,json.dumps(d)],cwd=host.B/'rpent',env=host.env,stdout=f,stderr=f,timeout=180)
        print(key(d),rc,flush=True)
        return rc
    with ThreadPoolExecutor(15)as pool:codes=list(pool.map(run,trials))
    assert not any(codes)
    (HERE/'watch180_replay.json').write_text(json.dumps([read(out/(key(d)+'.json'))for d in trials]))
if __name__=='__main__':
    if len(sys.argv)>1:
        try:replay(json.loads(sys.argv[1]));os._exit(0)
        except Exception:traceback.print_exc();os._exit(1)
    batch()
