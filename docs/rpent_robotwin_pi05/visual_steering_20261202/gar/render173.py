"""Redraw 3 x 50 actual one-step GAR action proposals, excluding all setup actions."""
from render169 import painter,project,save_json
from pathlib import Path
import numpy as np,json,sys,hashlib,subprocess
from PIL import Image
SEEDS=(104,198,340)
def clip(source,root,seed):
    routes=[];rgb=[];xy=[]
    for j in range(3):
        path=source/f'{seed}-{j}.npz'
        with np.load(path)as z:
            h=json.loads(str(z['meta']))
            k=h['slot'];col=h['col'];arm=col//7
            p=np.asarray(h['head']['intrinsic_K'])@np.asarray(h['head']['extrinsic_cv'])
            assert h['checkpoint']==100000 and h['frame0_equal']
            assert z['commands'].shape==(50,14) and np.isfinite(z['commands']).all()
            xyz=z['tcp'][:,:,:3]
            tcp=np.stack([project(xyz[:,i],p) for i in (0,1)],1)
            plan=tcp.copy();plan[1:,arm]=project(z['plan'],p)
            a=z['rgb'];assert a.shape==(51,3,240,320,3)
            assert np.any(a[1:,0]!=a[:-1,0],axis=(1,2,3)).all()
            if not j:
                initial=a[0].copy();q=z['q'][0];prev=z['prefix'];goals=[]
            assert np.array_equal(initial,a[0])and np.array_equal(q,z['q'][0])and np.array_equal(prev,z['prefix'])
            rgb.append(a[:,0].copy())
            through=np.where(np.arange(51)<k,k,50)
            xy.append(dict(tcp=tcp,obj=project(z['world'][:,0],p),goal=k,through=through,arm=np.full(51,arm),begin=0,plan=plan,goal_uv=project(z['dest'][None],p)[0]))
            goals.append(z['target'])
            routes.append(dict(level=h['level'],target=z['target'].tolist(),generated=z['commands'][k-1,col:col+6].tolist(),
                               executed=z['q'][k,col:col+6].tolist(),frames=51,slot=k,source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                               delta_z_cm=round(float((z['world'][k,0,2]-z['world'][0,0,2])*100),2),
                               separation_mm=round(1000*float(np.linalg.norm(z['dest']-xyz[k,arm])),2)))
    axis=int(np.argmax(abs(goals[-1]-goals[0])))
    for r in routes:
        for t in ('target','generated','executed'):r[t+'_angle']=round(float(np.rad2deg(r[t][axis])),2)
    return dict(seed=seed,stage=h['stage'],slot=k,goal=k,source_start=h['command_start'],arm=arm,joint=axis+1,routes=routes),rgb,xy
def build(root,ff,fps,seeds,source):
    report=dict(model='gar170-one',step=100000,noise=143,fps=fps,scenes=[])
    root.mkdir(exist_ok=True,parents=True)
    (root/'video').mkdir(exist_ok=True)
    for seed in seeds:
        if (root/f'report-{seed}.json').exists():continue
        scene,rgb,xy=clip(source,root,seed);k=scene['goal'];frames=51
        for label in ('marked','clean'):
            name=root/'video'/f'{seed}-{label}.mp4'
            size=(1920,480)if label=='marked'else (960,240)
            proc=subprocess.Popen([ff,'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','%dx%d'%size,'-framerate',str(fps),'-i','-','-an','-vcodec','libx264','-threads','4','-crf','15','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart',str(name)],stdin=subprocess.PIPE)
            with proc.stdin as pipe:
                for t in range(frames):
                    if label=='marked':
                        out=Image.new('RGB',size)
                        for j in range(3):out.paste(painter(rgb[j][t],xy[j],j,t),(640*j,0))
                        pipe.write(out.tobytes())
                    else:pipe.write(np.concatenate([a[t]for a in rgb],axis=1).tobytes())
            assert proc.wait()==0
            # Verify decoded length and correspondence of each frame to its own branch.
            p=subprocess.Popen([ff,'-v','error','-i',str(name),'-f','rawvideo','-pix_fmt','rgb24','-'],stdout=subprocess.PIPE)
            diff=[]
            for t in range(frames):
                frame=p.stdout.read(size[0]*size[1]*3)
                image=Image.frombytes('RGB',size,frame)
                if label=='marked'and t==k:image.save(root/'video'/f'{seed}-goal.jpg',quality=94,subsampling=0)
                restored=np.array(image.resize((960,240),Image.Resampling.BOX)).astype(float)
                diff.append([round(float(abs(restored[:,j*320:(j+1)*320]-rgb[j][t]).mean()),4) for j in range(3)])
            assert not p.stdout.read(1)and p.wait()==0
            assert np.max(diff)<(10 if label=='marked' else 5)
            scene[label]=dict(frames=frames,mean_abs_diff=round(float(np.mean(diff)),3),max_abs_diff=round(float(np.max(diff)),3),sha256=hashlib.sha256(name.read_bytes()).hexdigest())
            print(seed,label,scene[label],flush=True)
        save_json(root/f'report-{seed}.json',scene)

if __name__=='__main__':
    root=Path(sys.argv[1]);source=root/'source'
    build(root,sys.argv[2],10,[i for i in SEEDS if (source/f'{i}-2.npz').exists()],source)
