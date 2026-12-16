"""Preview the issued actions in a separate CPU simulator. No future observations or outcomes."""
import os, sys, json
from pathlib import Path
import numpy as np

def push_cut(xyz, start):
    """First abrupt translation during initial approach, followed by escape in this issued chunk."""
    delta=xyz-xyz[0]
    disp=np.linalg.norm(delta[:,:2],axis=1)
    hits=np.flatnonzero(disp>=.06)
    if not len(hits):return
    i=int(hits[0])
    if i>65 or np.max(delta[:max(1,i),2])>.05:return
    if np.min(delta[i:i+11,2])<-.10:
        return max(start+1,i-4)

def api():
    script=Path(__file__).with_name('cabinet_cpu_replay.py')
    namespace=dict(__name__='__main__',__file__=str(script))
    exec(compile(script.read_text().split('if __name__=="__main__":')[0],str(script),'exec'),namespace)
    namespace['enable']()
    return namespace

def forecast(sim,seed,actions):
    ep=sim['restore'](seed)
    xyz=[sim['points'](ep.task)[0].copy()]
    for act in actions:
        ep.task.take_action(act.astype(np.float64),action_type='qpos')
        xyz.append(sim['points'](ep.task)[0].copy())
    return np.array(xyz)

def audit(sim,H,shard,count):
    from time import monotonic
    tags=['fixed73-recenter-44500','recenter-best','regrasp50k-best','recenter-final']
    seeds=sim['read'](sim['B']/'public/cabinet-train-origin192-v1.json')['seeds']
    for seed in seeds[shard::count]:
        for tag in tags:
            dst=H/f'fall75/{tag}-{seed}.json'
            if dst.exists():continue
            p=sim['EVALUATION']/f'cabinet-{tag}-cabinet-train-origin192-v1/formal/A/seed-{seed}'
            tape=[]
            for j in (0,50):
                c=list(map(json.loads,(p/'chunks.jsonl').read_text().splitlines()))[j//50]
                if c['route']!=['task']:break
                with np.load(p/f'input-{j:04}.npz')as f:tape.extend(f['actions'])
            before=monotonic()
            xyz=forecast(sim,seed,tape)
            pred=push_cut(xyz[:51],0)
            if not pred and len(tape)>50:pred=push_cut(xyz,50)
            with np.load(p/'scorer.npz')as f:y=f['step_xyz_tcp_grip_qpos'][:len(tape),1:4]
            err=float(np.max(abs(y-xyz[1:])))
            fallen=bool(np.min(y[:,2]-xyz[0,2])<-.1)
            out=dict(seed=seed,tag=tag,cut=pred,fallen=fallen,max_error=err,seconds=monotonic()-before)
            dst.write_text(json.dumps(out))
            if pred or fallen or err>1e-5:print(out,flush=True)

def predict(sim,seed,tape,mode):
    from cabinet_judge75 import carry_risk
    ep=sim['restore'](seed);task=ep.task
    start=len(tape)-50
    rows=[sim['points'](task).copy()]
    for cmd in tape:
        task.take_action(cmd.astype(np.float64),action_type='qpos')
        rows.append(sim['points'](task).copy())
        if task.eval_success:break
    full=np.asarray(rows)
    if mode=='push':
        cut=push_cut(full[:,0],start)
        alert=['prevent',cut] if cut else None
    else:
        alert=carry_risk(full,start,tape[start:,6],bool(task.eval_success))
    return dict(entry=full[start].tolist(),alert=alert)

if __name__=='__main__':
    sim=api()
    if sys.argv[1]=='audit':
        audit(sim,Path(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]))
    else:
        mode,seed,path,out=sys.argv[1:]
        assert mode in ('push','carry')
        tape=np.load(path)
        assert tape.ndim==2 and tape.shape[1]==14 and 50<=len(tape)<=750
        Path(out).write_text(json.dumps(predict(sim,int(seed),tape,mode)))
    os._exit(0)
