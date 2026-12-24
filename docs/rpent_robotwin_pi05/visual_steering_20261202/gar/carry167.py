"""Reproduce three archived 44k responses in the CPU simulator. No new inference."""
from pathlib import Path
import gc, json, hashlib, io, zipfile
import numpy as np
from PIL import Image
from cabinet_preview75 import api
from planner119 import Arm
from response159 import M, W, D, read

def sha(x):
    return hashlib.sha256(x.tobytes()).hexdigest()

def run(out):
    sim = api()
    rows = read(D/'manifest.json')
    roll = M.parent/'one-selection143/rollouts'
    raw = W/'gar152-one-global_step_44000-follow.npz'
    cfg = read(raw.with_suffix('.json'))
    info = {r['name']: r for r in cfg['rows']}
    print('source',cfg['step'],cfg['summary']['carry'], flush=True)
    zen = []
    with np.load(raw) as archive, zipfile.ZipFile(out,'w',8,compresslevel=1) as pack:
        for seed in (340,201,144):
            name = f'{seed}-carry'
            refs = {r['branch']: r for r in rows if r.get('group')==name}
            base = refs[0]
            t = base['anchor']
            k = base['goals'][0]-t
            assert k == info[name]['slot'] and base['col']==0
            init = read(next(roll.glob('*/formal/A/seed-'+str(seed)+'/initial.json')))
            cam = init['camera']
            P = np.asarray(cam['intrinsic_K']) @ np.asarray(cam['extrinsic_cv'])[:3]
            with np.load(M/'follow-bank154'/(name+'.npz')) as bank:
                actions, obs, rgb = bank['commands_a'],bank['state'],bank['rgb']
                assert np.array_equal(actions[:t],bank['commands_b'][:t])
            note = dict(seed=seed,at=t,slot=k,text=base['text'],projection=P.tolist(),
                        response=info[name],frame=sha(rgb),state=sha(obs),routes=[])
            def picture(path,img):
                buf = io.BytesIO()
                Image.fromarray(img).save(buf,format='PNG')
                pack.writestr(path,buf.getvalue())
            picture(f'{seed}/input.png',rgb[0])
            for l,level in enumerate((0,.5,1)):
                r = refs[level]
                assert r['anchor']==t and r['goals'][0]==t+k
                path = D/r['key']
                states = np.load(D/'state'/(r['key']+'.npy'))
                assert np.array_equal(states[t],obs)
                frame = np.load(path/'rgb.npy',mmap_mode='r')
                assert t+50 < len(frame)
                fdelta = float(np.mean(abs(frame[t].astype(float)-rgb)))
                if l==0: orig=frame[t].copy()
                unchanged = bool(np.array_equal(frame[t],orig))
                for i in range(51):
                    picture(f'{seed}/{l}/{i}.png',frame[t+i,0])
                pred = archive[f'{name}-{level}']
                assert pred.shape==(50,14) and np.isfinite(pred).all()
                target = states[t+k,:6]
                ep = sim['restore'](seed)
                task = ep.task
                arm = Arm(task.robot,'left')
                for act in actions[:t]:
                    task.take_action(act.copy(),action_type='qpos')
                def measure():
                    st = ep.env._robot_state(ep.sub)
                    return np.r_[st['left_tcp_pose'][:3],sim['points'](task)[0,:3],st['qpos_target14']].astype(np.float64)
                rec = [measure()]
                assert np.array_equal(rec[0][6:].astype(np.float32),obs)
                if l==0: initial=rec[0]
                assert np.array_equal(initial,rec[0])
                for act in pred:
                    task.take_action(act.copy(),action_type='qpos')
                    rec.append(measure())
                rec = np.asarray(rec)
                goal = arm.fk(target)[:3]
                plan = np.vstack([initial[:3],*[arm.fk(x[:6])[:3] for x in pred]])
                demo = np.load(path/'execution.npz')['physical'][t-1:t+50]
                assert np.allclose(demo[0,6:9],rec[0,:3],atol=1e-5) and np.allclose(demo[0,:3],rec[0,3:6],atol=1e-5)
                forward = np.array([arm.fk(x[:6])[:3] for x in states[t:t+51]])
                assert fdelta == 0 and unchanged
                print(seed,level,'object dz / cm',100*(rec[k,5]-rec[0,5]),flush=True)
                def points(x):return np.round(x,7).tolist()
                note['routes'].append(dict(level=level,goal=points(goal),target=points(target),output=points(pred[k-1,:6]),
                   plan=points(plan),tcp=points(rec[:,:3]),obj=points(rec[:,3:6]),demo=points(forward),raw=points(demo),
                   rgb_diff=fdelta,same_demo_frame=unchanged))
                buf = io.BytesIO()
                np.savez_compressed(buf,commands=pred,initial_state=obs,goal=target,physics=rec,teacher=states[t:t+51])
                pack.writestr(f'{seed}/{l}/motion.npz',buf.getvalue())
                del ep,task,arm
                gc.collect()
            zen.append(note)
        pack.writestr('cases.json',json.dumps(dict(model=cfg['model'],step=cfg['step'],noise_seed=143,
                         summary=cfg['summary']['carry'],source=sha(np.frombuffer(raw.read_bytes(),dtype=np.uint8)),
                         scenes=zen),separators=(',',':'),allow_nan=False))
    print('complete',out.stat().st_size,flush=True)

if __name__=='__main__':
    run(W/'selected167.zip')
