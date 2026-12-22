"""Collect original head RGB and project actual end-effector positions and pose requests."""
from pathlib import Path
import sys,json,io,zipfile,numpy as np

def outputs(root):
    from cabinet_preview75 import api
    from planner119 import Arm
    labels={(v['step'],v['mode']):v['label']for v in json.loads((root/'candidates-all.json').read_bytes())}
    ep=api()['restore'](572)
    arms={0:Arm(ep.task.robot,'left'),7:Arm(ep.task.robot,'right')}
    def files(w,name):
        return root/'rollouts'/labels[w,name]/'formal/A'
    for w in (48000,50000,45000):
        auto=files(w,'guided-k0')
        rx=files(w,'reactive')
        for f in sorted(rx.glob('seed-*'),key=lambda f:int(f.name[5:])):
            result=json.loads((f/'result.json').read_bytes())
            events=[r for r in map(json.loads,(f/'reaction.jsonl').read_bytes().splitlines()) if r['outcome']in ('regenerated','reobserved')]
            if not events and result['native_success']:continue
            seed=result['seed']
            key=f'{w//1000}-{seed}'
            ini=json.loads((f/'initial.json').read_bytes())
            def project(data):
                xyz=np.array(data).reshape((-1,3))
                cam=ini['camera']
                v=np.c_[xyz,np.ones(len(xyz))]@np.asarray(cam['extrinsic_cv'])[:3].T@np.asarray(cam['intrinsic_K']).T
                pix=(v[:,:2]/np.maximum(v[:,2:],1.e-9)).round(3)
                return [a.tolist() if z>0 and 0<=a[0]<320 and 0<=a[1]<240 else None for a,z in zip(pix,v[:,2])]
            goals=[]
            for event in events:
                for goal in event['decision']['goals']:
                    if len(goal['values'])==6:
                        q=np.array(goal['values'])
                        xyz=arms[goal['offset']].fk(q)[:3]
                        goals.append([event['start']+goal['slot'],goal['role'],project(xyz)[0],np.round(xyz,7).tolist(),goal['offset']])
            row={'id':key,'goals':goals,'rgb':[],'paths':[]}
            for k,folder in enumerate((auto/f.name,f)):
                info=json.loads((folder/'initial.json').read_bytes())
                assert info['camera']==ini['camera']
                with np.load(folder/'executed142.npz')as tr:
                    paths={a:project(np.vstack((init,tr[a])))for a,init in [('left_tcp_xyz',ini['tcp']['left']),('right_tcp_xyz',ini['tcp']['right']),('object_xyz',ini['xyz'][0])]}
                    n=len(tr['issued14'])
                    row['paths'].append(paths)
                frames=[]
                files_=sorted((int(x.stem.split('-')[-1]),x)for x in folder.glob('input-*.npz'))
                for t,npy in files_+[(n,folder/'terminal142.npz')]:
                    with np.load(npy)as v:
                        a=v['head' if t==n else 'model_head']
                        assert a.shape==(240,320,3)and a.dtype==np.uint8
                    frames.append(t)
                    yield f'{key}/{k}-{t}.rgb',a.tobytes()
                row['rgb'].append(frames)
            assert row['rgb'][0][0]==row['rgb'][1][0]==0
            yield f'{key}/pair.json',json.dumps(row,separators=(',',':')).encode()

if __name__=='__main__':
    root,output=map(Path,sys.argv[1:])
    samples=0
    with zipfile.ZipFile(output.with_suffix('.part'),'w',compression=zipfile.ZIP_DEFLATED,compresslevel=2)as out:
        for k,v in outputs(root):
            out.writestr(k,v)
            if k.endswith('.json'):samples+=1
    assert samples==65
    output.with_suffix('.part').replace(output)
    print('wrote',samples,output.stat().st_size,flush=True)
