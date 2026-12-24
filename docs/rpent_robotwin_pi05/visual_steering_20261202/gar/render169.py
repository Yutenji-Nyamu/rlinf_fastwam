"""Redraw the full episode, one visible movement at a time from native RGB, time-aligned state and proposed actions. No simulator needed."""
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
def sections(m,actions):
    # All ranges are half-open for drawing. The last control step has no future.
    ev=m['events'];at=m['at'];end=m['steps'];turn=m['turn']
    release=int(np.flatnonzero(actions[turn:,6]>.05)[0])+turn
    stops=[ev[k][1] for k in ('approach','pick','close','front','align','grab')]
    bounds=[0,*stops,at,m['goal'],turn,release,end]
    assert all(a<b for a,b in zip(bounds,bounds[1:]))
    names=['靠近物品','下探','抓稳物品','伸向把手','对准把手','握住把手','拉开抽屉','抬升','横移','放置','松手']
    return [dict(begin=a,end=b,arm=int(3<=i<=6),name=names[i])for i,(a,b) in enumerate(zip(bounds,bounds[1:]))]
def trace(m,c):
    meta=json.loads(str(m['meta']));at=meta['at'];n=meta['steps'];goal=meta['goal']
    P=c['projection'];stages=sections(meta,m['actions'])
    plan=np.stack([project(m['planned_xyz'][:n+1,i,:3],P) for i in range(2)],1)
    measured=np.stack([project(m['tcp'][:,i,:3],P) for i in range(2)],1)
    obj=project(m['world'][:,0,:],P)
    assert len(plan)==len(measured)==len(obj)==n+1
    assert at+int(c['slot'])==goal and np.array_equal(m['q'][at:at+51],c['q'])
    assert np.array_equal(m['actions'][:at],c['prefix']) and np.array_equal(m['actions'][at:at+50],c['commands'])
    assert c['known'].sum()==6 and c['known'][goal-at-1,:6].all()
    which=np.searchsorted([st['end'] for st in stages],np.arange(n+1),side='right')
    visible_end=np.array([st['end'] for st in stages]+[n])[which]
    arm=np.array([st['arm'] for st in stages]+[0])[which]
    assert (visible_end[:-1]>np.arange(n)).all() and visible_end[-1]==n
    assert visible_end[at]==goal and visible_end[goal]==meta['turn']
    height=(m['world'][:,0,2]-m['world'][at,0,2])*100
    data=dict(plan=plan,tcp=measured,obj=obj,which=which,through=visible_end,arm=arm,begin=at,goal=goal,goal_uv=c['goal_uv'])
    info=dict(level=meta['route'],steps=n,stop=meta['turn'],stages=stages,height=height.round(3).tolist(),release=stages[-1]['begin'],
              target_height=round(float(c['target_xyz'][2]-m['tcp'][at,0,2])*100,2),
              settled=bool(meta['settled']),succeeded=bool(meta['success']))
    return data,info
def painter(v,xy,j,t):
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
    t=min(t,len(xy['tcp'])-1); end=int(xy['through'][t]); a=int(xy['arm'][t])
    k=xy['goal'];arm_start=t
    while arm_start>0 and xy['arm'][arm_start-1]==a and arm_start>t-24:arm_start-=1
    tcp=list(map(pos,xy['tcp'][arm_start:t+1,a]))
    obj=list(map(pos,xy['obj'][max(0,t-24):t+1]))
    # Slice in time before projection is drawn. Never expose a later stage.
    path=[tcp[-1],*map(pos,xy['plan'][t+1:end+1,a])]
    if len(path)>1 and math.dist(path[0],path[-1])>13:
        line(path,color,8,True)
        x,y=path[-1]
        for r,w,c in ((14,8,INK),(14,4,color)):d.ellipse((x-r,y-r,x+r,y+r),outline=c,width=w)
    line(tcp,color,9)
    line(obj,AMBER,6)
    pointer(tcp[-1],color,15)
    pointer(obj[-1],AMBER,11)
    if xy['begin']<=t<=k:
        goal=pos(xy['goal_uv']);x,y=goal
        for radius,c in [(23,INK),(20,'white'),(15,PINK)]:
            d.polygon(((x-radius,y),(x,y-radius),(x+radius,y),(x,y+radius)),fill=c)
        if math.dist(goal,tcp[-1])<26:
            x,y=tcp[-1]
            for w,c in ((8,INK),(5,color)):d.ellipse((x-28,y-28,x+28,y+28),outline=c,width=w)
    return im.resize((640,480),Image.Resampling.LANCZOS)
def assemble(root,seed):
    source=root/'source'
    with np.load(source/f'{seed}-prefix.npz') as pre:prefix=pre['rgb']
    with np.load(source/f'{seed}-wrist.npz') as w:assert len(json.loads(str(w['meta'])))==len(prefix)
    rgb=[];xy=[];routes=[]
    for j in range(3):
        key=f'{seed}-{j}-'
        with np.load(source/(key+'motion.npz')) as m,np.load(source/(key+'carry.npz'))as c,np.load(source/(key+'rgb.npz')) as z,np.load(source/(key+'tail.npz')) as o:
            v,r=trace(m,c);n=r['steps'];at=v['begin'];k=v['goal'];end=at+50
            assert len(prefix)==at and z['begin']==end+1 and int(z['success'])==n and bool(z['stable']) and z['join_equal'].all()
            assert r['settled'] and r['succeeded'] and len(json.loads(str(z['meta'])))==n-end
            assert np.array_equal(o['state'],c['q'][-1].astype(np.float32))
            assert np.array_equal(o['commands'],m['all_plan'][end:])
            assert np.array_equal(o['noise'],np.load(source/'noise143.npy'))
            frames=np.concatenate([prefix,c['rgb'],z['rgb']])
            assert frames.shape==(n+1,3,240,320,3)
            if j==0:anchor=frames[at].copy()
            assert np.array_equal(anchor,frames[at])
            r['frame_sha256']=hashlib.sha256(frames.tobytes()).hexdigest()
            r['consecutive_changes']=[int(np.any(frames[1:,i]!=frames[:-1,i],axis=(1,2,3)).sum())for i in range(3)]
            assert min(r['consecutive_changes'])>n*.96
            rgb.append(frames[:,0].copy());xy.append(v);routes.append(r)
            np.savez_compressed(source/f'{seed}-{j}-overlay.npz',**v)
    last=max(r['steps']for r in routes)
    rgb=[np.concatenate([a,np.repeat(a[-1:],last+1-len(a),axis=0)])for a in rgb]
    return dict(seed=seed,at=at,goal=k,slot=k-at,steps=last,routes=routes),rgb,xy
def build(root,ff,fps,seeds):
    report=dict(model='gar152-one',step=44000,noise=143,fps=fps,scenes=[])
    (root/'video').mkdir(exist_ok=True)
    for seed in seeds:
        scene,rgb,xy=assemble(root,seed);k=scene['goal'];frames=scene['steps']+1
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
        html=Path(__file__).with_name('watch169.html').read_text('utf8').replace('__DATA__',json.dumps(report,ensure_ascii=False))
        (root/'index.html').write_text(html,encoding='utf8')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('--ffmpeg',default='ffmpeg')
    ap.add_argument('--fps',type=float,default=20)
    ap.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    args=ap.parse_args()
    build(args.root,args.ffmpeg,args.fps,args.seeds)
