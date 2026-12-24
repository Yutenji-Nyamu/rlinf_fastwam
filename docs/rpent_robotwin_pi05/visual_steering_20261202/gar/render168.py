"""Redraw all marks from native RGB, time-aligned state and proposed actions. No simulator needed."""
from pathlib import Path
import sys, json, zipfile, io, subprocess, hashlib, math, argparse
import numpy as np
from PIL import Image, ImageDraw
SEEDS = (340,201,144)
TINT=('#46c7ff','#3ce6ba','#db91ff')
INK='#081d2d'
PINK='#ff2261'
AMBER='#ffb21e'
def save_json(p,d):
    p.write_text(json.dumps(d,ensure_ascii=False,indent=1,allow_nan=False)+'\n','utf8')
def project(points,P):
    xyz=np.asarray(points)
    q=np.c_[xyz,np.ones(len(xyz))]@P.T
    assert q[:,2].min()>0
    return q[:,:2]/q[:,2:]
def metadata(root):
    with zipfile.ZipFile(root/'trajectories.zip')as z:
        base=json.loads(z.read('cases.json'))
        cases=[]
        for s in base['scenes']:
            seed=s['seed'];k=s['slot']; records=[]; first=None
            for j,r in enumerate(s['routes']):
                file=root/'raw'/f'{seed}-{j}.npz'
                with np.load(file,allow_pickle=False)as a,np.load(io.BytesIO(z.read(f'{seed}/{j}/motion.npz')),allow_pickle=False)as m:
                    meta=json.loads(str(a['meta']))
                    assert meta['seed']==seed and meta['slot']==k and meta['level']==r['level'] and meta['command_start']==s['at']
                    assert meta['frame0_equal'] and len(meta['wrist'])==51
                    rgb=a['rgb']
                    if j==0:first=rgb[0].copy();prefix=a['prefix'];state=a['q'][0]
                    assert np.array_equal(first,rgb[0]) and np.array_equal(prefix,a['prefix']) and np.array_equal(state,a['q'][0])
                    assert hashlib.sha256(rgb[0].tobytes()).hexdigest()==s['frame']
                    assert np.array_equal(a['commands'],m['commands']) and np.array_equal(a['target'],m['goal'])
                    assert np.array_equal(m['initial_state'],a['q'][0].astype(np.float32))
                    measured=np.c_[a['tcp'][:,0,:3],a['world'][:,0,:],a['q']]
                    err=abs(measured-m['physics']).max()
                    assert err<1e-6
                    assert rgb.shape==(51,3,240,320,3)
                    K=np.array(meta['head']['intrinsic_K'])
                    P=K@np.array(meta['head']['extrinsic_cv'])[:3]
                    assert np.allclose(P,s['projection'],atol=1e-6)
                    assert np.array_equal(a['target'],m['teacher'][k,:6])
                    goal=project([r['goal']],P)[0]
                    obj=a['world'][:,0]; left=a['tcp'][:,0,:3]
                    mask=np.zeros((50,14),bool);mask[k-1,:6]=True
                    g=np.zeros((50,14),np.float32);g[k-1,:6]=a['target']
                    np.savez_compressed(root/'raw'/f'{seed}-{j}-overlay.npz',guide=g,known=mask,slot=k,
                        target_xyz=r['goal'],tcp_plan_xyz=r['plan'],tcp_measured_xyz=left,
                        world_xyz=obj,projection=P,goal_uv=goal,plan_uv=project(r['plan'],P),
                        tcp_uv=project(left,P),object_uv=project(obj,P))
                    delta=(obj[:,2]-obj[0,2])*100
                    records.append(dict(level=r['level'],height=delta.round(3).tolist(),
                        target_height=round(100*(r['goal'][2]-left[0,2]),3),
                        state_err=float(err),initial_equal=meta['frame0_equal'],
                        distinct=[int(np.any(rgb[1:,v]!=rgb[:-1,v],axis=(1,2,3)).sum()) for v in range(3)],
                        projection=goal.round(2).tolist()))
            cases.append(dict(seed=seed,at=s['at'],slot=k,task=s['text'],routes=records))
        report=dict(model=base['model'],step=base['step'],noise=base['noise_seed'],source=base['source'],scenes=cases)
        save_json(root/'verification.json',report)
        return report
def painter(v,xy,j,t,k):
    im=Image.fromarray(v).resize((1280,960),Image.Resampling.BILINEAR)
    d=ImageDraw.Draw(im)
    color=TINT[j]
    def pos(point):return tuple(round(float(x)*4)for x in point)
    def dot(p,r,c):d.ellipse((p[0]-r,p[1]-r,p[0]+r,p[1]+r),fill=c,outline=INK,width=4)
    def line(pts,c,w,dash=False):
        if len(pts)<2:return
        if dash:
            segments=[]; phase=0.
            for a,b in zip(pts,pts[1:]):
                length=math.dist(a,b)
                if length<.1:continue
                for i in range(math.ceil((phase+length)/38)):
                    u=max(0.,38*i-phase);v=min(length,38*i+22-phase)
                    if v>u:segments.append([tuple(round(x+(y-x)*s/length)for x,y in zip(a,b)) for s in (u,v)])
                phase=(phase+length)%38
        else:segments=[pts]
        for col,width in ((INK,w+5),(c,w)):
            for seg in segments:d.line(seg,fill=col,width=width,joint='curve')
    def pointer(p,c,rad=13):
        x,y=p
        if rad<=x<1280-rad and rad<=y<960-rad:dot(p,rad,c);return
        x=max(19,min(x,1261));y=max(19,min(y,941))
        a=math.atan2(p[1]-y,p[0]-x)
        for size,col in [(19,INK),(14,c)]:
            d.polygon([(round(x+math.cos(a+u)*size),round(y+math.sin(a+u)*size))for u in (0,2.38,-2.38)],fill=col)
    tcp,plan,obj=[list(map(pos,xy[key]))for key in ('tcp_uv','plan_uv','object_uv')]
    goal=pos(xy['goal_uv'])
    line([tcp[t],*plan[t+1:]],color,7,True)
    line(tcp[:t+1],color,9)
    line(obj[:t+1],AMBER,6)
    if t<50:
        x,y=plan[-1]
        for r,w,c in ((14,8,INK),(14,4,color)):d.ellipse((x-r,y-r,x+r,y+r),outline=c,width=w)
    pointer(tcp[t],color,15)
    pointer(obj[t],AMBER,11)
    x,y=goal
    for radius,c in [(23,INK),(20,'white'),(15,PINK)]:
        d.polygon(((x-radius,y),(x,y-radius),(x+radius,y),(x,y+radius)),fill=c)
    if math.dist(goal,tcp[t])<26:
        x,y=tcp[t]
        for w,c in ((8,INK),(5,color)):d.ellipse((x-28,y-28,x+28,y+28),outline=c,width=w)
    return im.resize((640,480),Image.Resampling.LANCZOS)
def build(root,ff,fps):
    report=metadata(root);report['fps']=fps
    (root/'video').mkdir(exist_ok=True)
    for scene in report['scenes']:
        seed=scene['seed'];k=scene['slot']
        rgb=[];xy=[]
        for j in range(3):
            with np.load(root/'raw'/f'{seed}-{j}.npz') as a:rgb.append(a['rgb'][:,0].copy())
            with np.load(root/'raw'/f'{seed}-{j}-overlay.npz')as u:xy.append(dict(u))
        for label in ('marked','clean'):
            name=root/'video'/f'{seed}-{label}.mp4'
            size=(1920,480)if label=='marked'else (960,240)
            proc=subprocess.Popen([ff,'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','%dx%d'%size,'-framerate',str(fps),'-i','-','-an','-vcodec','libx264','-threads','4','-crf','15','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart',str(name)],stdin=subprocess.PIPE)
            with proc.stdin as pipe:
                for t in range(51):
                    if label=='marked':
                        out=Image.new('RGB',size)
                        for j in range(3):out.paste(painter(rgb[j][t],xy[j],j,t,k),(640*j,0))
                        pipe.write(out.tobytes())
                    else:pipe.write(np.concatenate([a[t]for a in rgb],axis=1).tobytes())
            assert proc.wait()==0
            # Verify decoded length and correspondence of each frame to its own branch.
            p=subprocess.Popen([ff,'-v','error','-i',str(name),'-f','rawvideo','-pix_fmt','rgb24','-'],stdout=subprocess.PIPE)
            diff=[]
            for t in range(51):
                frame=p.stdout.read(size[0]*size[1]*3)
                image=Image.frombytes('RGB',size,frame)
                if label=='marked'and t==k:image.save(root/'video'/f'{seed}-goal.jpg',quality=94,subsampling=0)
                restored=np.array(image.resize((960,240),Image.Resampling.BOX)).astype(float)
                diff.append([round(float(abs(restored[:,j*320:(j+1)*320]-rgb[j][t]).mean()),4) for j in range(3)])
            assert not p.stdout.read(1)and p.wait()==0
            assert np.max(diff)<(10 if label=='marked' else 5)
            scene[label]=dict(frames=51,mean_abs_diff=round(float(np.mean(diff)),3),max_abs_diff=round(float(np.max(diff)),3),sha256=hashlib.sha256(name.read_bytes()).hexdigest())
            print(seed,label,scene[label],flush=True)
    save_json(root/'verification.json',report)
    html=Path(__file__).with_name('watch168.html').read_text('utf8').replace('__DATA__',json.dumps(report,ensure_ascii=False))
    (root/'index.html').write_text(html,encoding='utf8')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('--ffmpeg',default='ffmpeg')
    ap.add_argument('--fps',type=float,default=10)
    args=ap.parse_args()
    build(args.root,args.ffmpeg,args.fps)
