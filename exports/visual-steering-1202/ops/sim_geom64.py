"""Offline matched observations for the Dojo table diagnostic."""
from pathlib import Path
import numpy as np
from sim_ground64 import Table,cv2
import sys,time,json,io,zipfile
def build(root):
    cv2.setNumThreads(1)
    source=root.parent/'accel61/policy3/0/case/worker'
    plate=np.load(root.parent/'profile58/DE/spatial/worker/usd/plate0.npz')['im0']
    target=root/'table'
    target.mkdir(exist_ok=True)
    x=np.load(source/'input0.npz')
    models=[Table(source,i,x['main'][i],x['view'][i-4],x[f'physics{i}'],plate)for i in range(4,8)]
    result=[]
    with zipfile.ZipFile(target/'inspect.zip','w')as z:
        for tick in range(50,700,50):
            t=time.monotonic()
            with np.load(source/f'input{tick}.npz')as data:
                ref=data['main'][4:]
                old=np.load(source/f'candidate{tick}.npy')
                variants=[obj.variants(old[j],data[f'physics{j+4}'])for j,obj in enumerate(models)]
            frames={k:np.stack([r[k]for r in variants]) for k in variants[0]}
            np.savez(target/f'views{tick}.npz',**frames)
            imgs=dict(old=old,**frames)
            stats={k:abs(arr.astype('f')-ref).mean(axis=(1,2,3)).tolist()for k,arr in imgs.items()}
            result.append(dict(step=tick,mae=stats,wall=time.monotonic()-t))
            if tick in (50,200,350,650):
                for i in range(4):
                    for key,v in dict(native=ref,**imgs).items():
                        z.writestr(f'{tick}-{i}-{key}.jpg',cv2.imencode('.jpg',v[i,:,:,::-1],[1,95])[1].tobytes())
    print({k:np.mean([f['mae'][k]for f in result]) for k in stats},flush=True)
    (target/'pixel.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':build(Path(sys.argv[1]))
