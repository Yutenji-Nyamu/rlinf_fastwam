"""Use the three 169 source archives. Cut all cameras and overlays at the model handoff."""
from render169 import SEEDS,save_json,painter,trace
from pathlib import Path
from PIL import Image
import numpy as np,hashlib,subprocess,argparse,json
def clip(source,root,seed):
    folder=source/'source'
    out=root/'data';out.mkdir(exist_ok=True)
    rgb=[];xy=[];routes=[]
    for j in range(3):
        label=f'{seed}-{j}-'
        with np.load(folder/(label+'motion.npz')) as m,np.load(folder/(label+'carry.npz')) as c,np.load(folder/(label+'rgb.npz'))as post,np.load(folder/(label+'tail.npz'))as tail:
            v,r=trace(m,c)
            at=v['begin'];k=v['goal']-at;n=r['steps']-at
            assert n>50 and len(c['commands'])==50 and post['begin']==at+51 and post['join_equal'].all()
            a=m['actions'][at:]
            assert np.array_equal(a,np.concatenate([c['commands'],tail['commands'][:n-50]]))
            assert np.array_equal(tail['state'],m['q'][at+50].astype(np.float32))
            assert r['succeeded'] and r['settled'] and post['stable']
            frames=np.concatenate([c['rgb'],post['rgb']])
            assert frames.shape==(n+1,3,240,320,3)
            if not j:ref=frames[0].copy()
            assert np.array_equal(ref,frames[0])
            for key in ('obj','tcp','arm','plan','which','through'):
                v[key]=v[key][at:].copy()
            v['through']-=at;v['which']-=v['which'][0]
            v.update(begin=0,goal=k)
            assert (v['through'][[0,k,50,n]]==[k,50,r['release']-at,n]).all()
            r.update(steps=n,stop=50,release=r['release']-at,height=r['height'][at:],
                     stages=[dict(z,begin=z['begin']-at,end=z['end']-at)for z in r['stages'] if z['begin']>=at],
                     original_end=at+n,model_commands=n,expert_commands=0)
            assert len(r['stages'])==4
            r['rgb_sha256']=hashlib.sha256(frames.tobytes()).hexdigest()
            r['commands_sha256']=hashlib.sha256(a.tobytes()).hexdigest()
            r['consecutive_changes']=[int(np.any(frames[1:,i]!=frames[:-1,i],axis=(1,2,3)).sum())for i in range(3)]
            assert min(r['consecutive_changes'])==n
            np.savez_compressed(out/f'{seed}-{j}.npz',**v,actions=a,q=m['q'][at:],tcp_xyz=m['tcp'][at:],grip=m['grip'][at:],world=m['world'][at:],guide=c['guide'],known=c['known'],noise=tail['noise'],source_start=at)
            xy.append(v);rgb.append(frames[:,0].copy());routes.append(r)
    last=max(r['steps']for r in routes)
    rgb=[np.concatenate([f,np.repeat(f[-1:],last+1-len(f),axis=0)])for f in rgb]
    return dict(seed=seed,source_start=at,at=0,goal=k,steps=last,slot=k,routes=routes),rgb,xy
def build(root,ff,fps,seeds,source):
    report=dict(model='gar152-one',step=44000,noise=143,fps=fps,scenes=[])
    root.mkdir(exist_ok=True,parents=True)
    (root/'video').mkdir(exist_ok=True)
    for seed in seeds:
        scene,rgb,xy=clip(source,root,seed);k=scene['goal'];frames=scene['steps']+1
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
    if all((root/f'report-{s}.json').is_file() for s in SEEDS):
        report['scenes']=[json.loads((root/f'report-{s}.json').read_bytes())for s in SEEDS]
        assert all(abs(s['marked']['frames']/fps-(s['steps']+1)/fps)<1e-9 for s in report['scenes'])
        save_json(root/'verification.json',report)
        html=Path(__file__).with_name('watch170.html').read_text('utf8').replace('__DATA__',json.dumps(report,ensure_ascii=False))
        (root/'index.html').write_text(html,encoding='utf8')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('source',type=Path)
    ap.add_argument('--ffmpeg',default='ffmpeg')
    ap.add_argument('--fps',type=float,default=20)
    ap.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    args=ap.parse_args()
    build(args.root,args.ffmpeg,args.fps,args.seeds,args.source)
