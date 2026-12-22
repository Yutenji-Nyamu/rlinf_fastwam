"""Export both executed and proposed controls. A plan is never assembled from later measured states."""
import hashlib,io,json,sys,zipfile,re
from pathlib import Path
import numpy as np
from cabinet_preview75 import api
from planner119 import Arm
load=lambda p:json.loads(p.read_bytes())
dump=lambda x:json.dumps(x,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
def scrub(data):
    if isinstance(data,dict):return {k:scrub(v)for k,v in data.items() if k not in ('checkpoint','directory','cwd','path')}
    if isinstance(data,list):return [scrub(v)for v in data]
    if isinstance(data,str) and re.search(r'/home/|/data2?/|/tmp/|https?://|@|[A-Za-z]:\\|token=|bearer ',data,re.I):raise ValueError('Unexpected metadata')
    return data
def main(root,out):
    here=Path(__file__).resolve().parent
    pairs=load(here/'pairs148.json')
    labels={(v['step'],v['mode']):v['label']for v in load(root/'candidates-all.json')}
    task=api()['restore'](572).task
    arms=[Arm(task.robot,name)for name in ['left','right']]
    index=[]; forecast={}
    with zipfile.ZipFile(out.with_suffix('.part'),'w',8,compresslevel=2)as z:
        for pair in pairs:
            ident=pair['id'];w,seed=map(int,ident.split('-'))
            forecast[ident]=[]
            for i,mode in enumerate(('guided-k0','reactive')):
                folder=root/'rollouts'/labels[w*1000,mode]/'formal/A'/f'seed-{seed}'
                prefix=f'traces/{ident}/'+('autonomous','reactive')[i]+'/'
                def put(name,data):z.writestr(prefix+name,data)
                ini=load(folder/'initial.json');res=load(folder/'result.json')
                steps=res['steps']
                assert seed==ini['seed']==res['seed'] and steps==pair['n'][i] and res['native_success']==pair['outcomes'][i]
                cam=ini['camera'];P=np.asarray(cam['intrinsic_K'])@np.asarray(cam['extrinsic_cv'])[:3]
                def project(x):
                    v=np.c_[x,np.ones(len(x))]@P.T
                    assert np.all(v[:,2]>0)
                    return v[:,:2]/v[:,2:]
                for fn in ['initial.json','result.json','review142.json']:
                    put(fn,dump(scrub(load(folder/fn))))
                for fn in ['chunks.jsonl']+(['reaction.jsonl'] if i else []):
                    data=[scrub(json.loads(x)) for x in (folder/fn).read_bytes().splitlines()]
                    if fn=='chunks.jsonl':chunks=data
                    put(fn,b''.join(dump(x)+b'\n' for x in data))
                files=['executed142.npz','terminal142.npz','scorer.npz']
                files.extend(f.name for f in sorted(folder.glob('proposal-*.npy')))
                for fn in files:
                    put(fn,(folder/fn).read_bytes())
                plans=[];world=[];uv=[];begins=[];ends=[];preview=[]
                with np.load(folder/'executed142.npz',allow_pickle=False)as a:issued=a['issued14']
                end=0
                for chunk in chunks:
                    start=chunk['start']
                    assert start==end
                    end=chunk['end']
                    f=folder/f'input-{start:04d}.npz'
                    with np.load(f,allow_pickle=False) as a:
                        assert set(a.files)=={'head','model_head','wrists','actions','state'}
                        commands=a['actions']
                    assert commands.shape==(50,14) and np.isfinite(commands).all()
                    assert 0<end-start<=50 and np.array_equal(commands[:end-start],issued[start:end])
                    put(f.name,f.read_bytes())
                    xyz=np.asarray([[arm.fk(a[j:j+6])[:3] for arm,j in zip(arms,(0,7))] for a in commands])
                    xy=project(xyz.reshape(-1,3)).reshape(50,2,2)
                    plans.append(commands);world.append(xyz);uv.append(xy);begins.append(start);ends.append(end)
                    preview.append(dict(start=start,end=end,xy=xy.round(3).tolist()))
                assert end==steps==len(issued) and len(chunks)==res['calls']
                forecast[ident].append(preview)
                buf=io.BytesIO()
                np.savez_compressed(buf,start=begins,end=ends,action14=plans,tcp_xyz=world,head_xy=uv,projection=P)
                put('planned149.npz',buf.getvalue())
                index.append(dict(id=ident,mode=mode,n=steps,success=res['native_success'],chunks=len(chunks)))
            print(ident,len(index),flush=True)
        assert len(forecast)==25 and len(index)==50
        z.writestr('traces/index.json',dump(index));z.writestr('traces/cases.json',dump(pairs))
    out.with_suffix('.part').replace(out)
    (here/'forecast149.json').write_bytes(dump(forecast))
    print('TOTAL',sum(x['n'] for x in index),sum(x['chunks'] for x in index),out.stat().st_size,flush=True)

if __name__=='__main__':main(*map(Path,sys.argv[1:]))
