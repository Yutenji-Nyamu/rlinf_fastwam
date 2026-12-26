"""Evaluate the two components of withdrawal in isolation and together. No network or GPU."""

from pathlib import Path
import sys,os,json,subprocess
Z=Path(__file__).resolve().parent
M=Z.parent
G=M.parent
sys.path.insert(0,str(M))
read=lambda p:json.loads(p.read_bytes())

def one(r,mode):
    import numpy as np
    from cabinet_preview75 import api
    trial=r['rejections'][0]
    at=trial['step']
    seed=r['seed'];ch=r['channel']
    key=f'90000-{ch}-{seed}'
    path=next((G/'handoff174/style-selection159/rollouts').glob(f'style{ch}-*-reactive-90000-*/formal/A/seed-{seed}'))
    alt=np.load(path/f'candidate-{at:04}-0.npy')[:24].copy()
    decision=next(q for q in map(json.loads,(path/'reaction.jsonl').read_bytes().splitlines())if q['outcome']=='rejected')
    goals=decision['attempts'][1]['goals']
    assert any(q['role']=='clear_open' and q['offset']==6 and q['slot']==12 and q['values']==[1.0]for q in goals)
    with np.load(next((Z/'repairs').glob(key+'-*.npz'))) as ref:
        prefix=ref['commands'][:at].copy()
        teacher=ref['commands'][at:at+24].copy()
        followup=ref['commands'][at+24:].copy()
        states=ref['world']
    sim=api();ep=sim['restore'](seed)
    for a in prefix:ep.task.take_action(a.copy(),action_type='qpos')
    def obs():
        st=ep.env._robot_state(ep.sub)
        return np.r_[sim['points'](ep.task).ravel(),st['left_tcp_pose'][:3]]
    initial=obs()
    assert np.array_equal(initial,states[at,:9])
    pose=ep.env._robot_state(ep.sub)['qpos_target14'].copy()
    if mode=='rule':
        q=np.repeat(pose[None].astype('d'),24,axis=0)
        q[:12,6]=np.linspace(pose[6],1.,13)[1:]
        q[12:,6]=1.
    else:
        q=alt.copy()
        q[:,6]=teacher[:,6]
    assert q[11,6]>=.8
    if mode!='jaw':
        target=next(x for x in goals if x['role']=='clear' and x['slot']==24 and x['offset']==0)
        q[:12,:6]=pose[:6]
        q[12:,:6]=np.linspace(pose[:6],target['values'],13)[1:]
    for a in q:ep.task.take_action(a.copy(),action_type='qpos')
    result=obs()
    def rise(x):return round(1000*(x[8]-initial[8]),3)
    row=dict(channel=ch,seed=seed,at=at,asked=1,planned12=round(float(alt[11,6]),5),replacement12=round(float(q[11,6]),5),
             teacher_mm=rise(states[at+24]),object_shift_mm=round(float(np.linalg.norm((result-initial)[:2])*1000),2))
    row['fixed_jaw_mm' if mode=='jaw' else 'clear_mm']=rise(result)
    if mode=='rule':
        for a in followup:
            ep.task.take_action(a.copy(),action_type='qpos')
            if ep.task.eval_success:break
        row['ok']=bool(ep.task.eval_success)
        for _ in range(200):ep.task.scene.step()
        row['hold']=bool(ep.task.check_success())
    (Z/f'{key}.{mode}.json').write_text(json.dumps(row))
if __name__=='__main__':
    mode=sys.argv[1]
    assert mode in ('jaw','clear','rule')
    if len(sys.argv)>2:
        import traceback
        try:one(json.loads(sys.argv[2]),mode);os._exit(0)
        except Exception:traceback.print_exc();os._exit(1)
    import runmaterial147 as host
    assert host.env['CUDA_VISIBLE_DEVICES']=='' and host.env['VK_DRIVER_FILES']=='/dev/null'
    from concurrent.futures import ThreadPoolExecutor
    causes={'closed_on_exit'}
    if mode=='rule':causes.add('no_retreat')
    rows=[r for r in read(Z/'repair180_reasons.json')['cases']if r['rejections']and r['rejections'][0]['details'][1]['reason'] in causes]
    assert len(rows)==(9 if mode=='rule' else 7)
    def go(r):
        key=f"90000-{r['channel']}-{r['seed']}"
        dest=Z/f'{key}.{mode}.json'
        if not dest.exists():
            with (Z/f'{key}.{mode}.log').open('w')as f:
                subprocess.run([host.AP,'-Bu',__file__,mode,json.dumps(r)],cwd=host.B/'rpent',env=host.env,stdout=f,stderr=f,check=True)
        return read(dest)
    with ThreadPoolExecutor(3)as pool:result=list(pool.map(go,rows))
    (Z/f'repair180_{mode}.json').write_text(json.dumps(result))
    print(result)
