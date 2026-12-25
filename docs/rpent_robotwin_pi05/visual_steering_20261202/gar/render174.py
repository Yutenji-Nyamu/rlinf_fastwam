"""Redraw 9 x 3 x 50 actual one-step GAR action proposals, excluding all setup actions."""
from render169 import painter,project,save_json
from pathlib import Path
import numpy as np,json,sys,hashlib,subprocess
from PIL import Image
SEEDS=(370,340,129,199,104,223,70,198,234)
from PIL import ImageDraw,ImageFont
from functools import lru_cache
@lru_cache(None)
def font(size):
    for face in ('arialbd.ttf','DejaVuSans-Bold.ttf','LiberationSans-Bold.ttf'):
        try:return ImageFont.truetype(face,size)
        except OSError:pass
    return ImageFont.load_default(size)
def annotate(im,scene,x,j,t):
    d=ImageDraw.Draw(im)
    r=scene['routes'][j]
    ink='#061827';red='#ff1647';white='#ffffff'
    k=scene['slot'];col=('#48cdff','#45efbe','#d5a0ff')[j]
    u,v=np.round(x['goal_uv']*2).astype(int)
    if scene['stage']=='grasp':
        wrist=Image.fromarray(x['wrist'][t]).resize((208,156),Image.Resampling.LANCZOS)
        im.paste(wrist,(418,310))
        d.rectangle((416,308,627,467),outline=ink,width=3)
        d.line((417,309,626,309),fill=col,width=3)
    if u<33:
        # Off-view direction without silently relocating the target.
        d.line([(max(0,u),v),(46,v)],white,width=7)
        d.line([(max(0,u),v),(46,v)],red,width=4)
        if u<0:
            d.polygon([(0,v),(18,v-12),(18,v+12)],fill=red,outline=ink,width=2)
            d.text((20,v+12),'OFF VIEW',font=font(13),fill=white,stroke_fill=ink,stroke_width=2)
        else:
            d.ellipse((u-4,v-4,u+4,v+4),fill=red,outline=white)
        u=57
    rr=23 if t!=k else 28
    # Color and halo both encode the target. The centre stays open at contact.
    for w,c in [(13,ink),(10,white),(6,red)]:
        d.line([(u,v-rr),(u+rr,v),(u,v+rr),(u-rr,v),(u,v-rr),(u+4,v-rr+4)],c,width=w,joint='curve')
    for dx,dy in [(0,-1),(0,1),(1,0),(-1,0)]:
        a=(u+dx*(rr+5),v+dy*(rr+5)); b=(u+dx*(rr+11),v+dy*(rr+11))
        d.line([a,b],ink,width=6);d.line([a,b],white,width=2)
    d.rounded_rectangle((14,12,291,76),10,fill=ink,outline=col,width=2)
    d.text((27,21),f"{'ABC'[j]}   J{scene['joint']}   {r['target_angle']:.1f}°",font=font(24),fill=white)
    d.text((28,49),f"TARGET   +{k:02}   /   {t:02} of 50",font=font(16),fill='#ff92ab')
    # Signed joint scale shared across the three panels, so pure rotations stay visible.
    a,b=sorted([p['target_angle'] for p in scene['routes'][::2]])
    xx=lambda z:min(606,max(380,392+202*(z-a)/(b-a)))
    d.rounded_rectangle((357,12,626,76),10,fill=ink)
    d.line([(379,36),(607,36)],'#9fb4bf',width=3)
    u=xx(r['target_angle'])
    d.polygon([(u,24),(u+11,35),(u,46),(u-11,35)],fill=red,outline=white,width=2)
    if t>=k:
        y=xx(r['generated_angle'])
        d.ellipse((y-6,30,y+6,42),fill=col,outline=ink,width=1)
        value=(str(round(r['delta_z_cm'],1))+' cm' if scene['stage']=='carry' else f"{r['generated_angle']:.1f}°")
        d.text((377,49),('OBJECT LIFT   ' if scene['stage']=='carry' else 'MODEL   ')+value,font=font(16),fill=col)
    else:
        d.text((377,49),'  JOINT TARGET',font=font(16),fill=white)
    return im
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
            xy.append(dict(wrist=a[:,1],tcp=tcp,obj=project(z['world'][:,0],p),goal=k,through=through,arm=np.full(51,arm),begin=0,plan=plan,goal_uv=project(z['dest'][None],p)[0]))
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
        if not all((source/f'{seed}-{j}.npz').exists() for j in range(3)):continue
        scene,rgb,xy=clip(source,root,seed);k=scene['goal'];frames=51
        for label in ('marked','clean'):
            name=root/'video'/f'{seed}-{label}.mp4'
            size=(1920,480)if label=='marked'else (960,240)
            proc=subprocess.Popen([ff,'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','%dx%d'%size,'-framerate',str(fps),'-i','-','-an','-vcodec','libx264','-threads','4','-crf','15','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart',str(name)],stdin=subprocess.PIPE)
            with proc.stdin as pipe:
                for t in range(frames):
                    if label=='marked':
                        out=Image.new('RGB',size)
                        for j in range(3):out.paste(annotate(painter(rgb[j][t],dict(xy[j],begin=52),j,t),scene,xy[j],j,t),(640*j,0))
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
            assert np.max(diff)<(34 if label=='marked' else 5)
            scene[label]=dict(frames=frames,mean_abs_diff=round(float(np.mean(diff)),3),max_abs_diff=round(float(np.max(diff)),3),sha256=hashlib.sha256(name.read_bytes()).hexdigest())
            print(seed,label,scene[label],flush=True)
        save_json(root/f'report-{seed}.json',scene)

if __name__=='__main__':
    root=Path(sys.argv[1]);source=root/'source'
    build(root,sys.argv[2],10,[i for i in SEEDS if (source/f'{i}-2.npz').exists()],source)