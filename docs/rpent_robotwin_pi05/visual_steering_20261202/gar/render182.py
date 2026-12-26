"""Time-aligned, full-resolution, three-way teacher replay. No interpolation between physics samples."""
from pathlib import Path
from functools import lru_cache
import hashlib,sys,subprocess,json,os
import numpy as np
from PIL import Image,ImageDraw,ImageFont
NAMES={0:'魔方',8:'牌盒',97:'订书机'}
MODES=['OGLP','GLOP','TOGETHER']
LABEL=['先开抽屉，再拿物品','先抬起物品，再开抽屉','抬升和拉柜同步']
SIDES=['左手','右手']
C=['#33E3FF','#FFAA48'];DARK='#071B2C';LIGHT='#F4F7FA';GREEN='#71EDB1'
FPS=15
@lru_cache(None)
def font(size):
    for f in ['msyhbd.ttc','msyh.ttc','NotoSansCJK-Bold.ttc']:
        try:return ImageFont.truetype(f,size)
        except OSError:continue
    raise RuntimeError('Chinese font required')
def project(a,cam):
    c=np.array(cam['extrinsic_cv']);K=np.array(cam['intrinsic_K'])
    v=a@c[:3,:3].T+c[:3,-1]
    v=v@K.T
    return (v[:,:2]/v[:,2:]+.5)*2.
def line(d,xy,c,th=4):
    pts=[tuple(x)for x in xy]
    if len(pts)>1:
        d.line(pts,fill='#082135',width=th+3,joint='curve')
        d.line(pts,fill=c,width=th,joint='curve')
def dashed(d,xy,c):
    lens=np.r_[0,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
    if lens[-1]<3:return
    for k in np.arange(0,lens[-1],16):
        steps=np.arange(k,min(k+10,lens[-1]+1))
        line(d,np.array([np.interp(steps,lens,column)for column in xy.T]).T,c,3)
def marker(d,xy):
    x,y=xy
    if x<0:
        d.rounded_rectangle((3,y-21,183,y+21),7,fill=DARK)
        d.text((64,y),'目标在画外',font=font(18),fill='#FFFFFF',anchor='lm')
        d.polygon([(5,y),(19,y-11),(19,y+11)],fill='#FF415D')
        x=41
    for r,c in [(18,DARK),(15,'white'),(12,'#FF1247'),(5,'white')]:
        d.polygon([(x-r,y),(x,y-r),(x+r,y),(x,y+r)],fill=c)
def load(root,seed,mode):
    p=root/'source'/f'{seed}-{mode}.npz'
    with np.load(p,allow_pickle=False) as z:
        row=json.loads(str(z['meta']));r=row['judge'];g=row['guide'];cam=row['camera']
        q=z['full_state'];rgb=z['rgb'];cmd=z['commands'];n=len(cmd)
        assert len(q)==n+1 and len(rgb)==n and r['success']and r['stable']
        ee=[project(q[:,a:a+3],cam)for a in (6,9)]
        goals=[(min(b,n),int(name in ('front','align','grab','pull')),name)for name,(a,b) in g['events'].items()if a<=n]
        events=sorted(goals)
        active=min(g['goals']);hand=g['col']//7
        entry=dict(key=g['key'],seed=seed,name=NAMES[seed],n=n,guide=active,side=hand,goal_q=cmd[active-1,g['col']:g['col']+6].tolist(),text=r['text'],task=r['order'],events=events,
                   grip=r['grip'],pull=r['pull'],lift=r['lift'],rise_mm=r['rise_mm'],aperture_mm=r['aperture_mm'],success=True,stable=True)
        return dict(e=ee,obj=project(q[:,:3],cam),im=rgb,meta=entry)
def panel(x,j,t,seed):
    r=x['meta'];side=r['side'];n=r['n'];goal=r['guide']
    img=Image.new('RGB',(640,654),DARK)
    v=Image.fromarray(x['im'][t,0]).resize((640,480),Image.Resampling.LANCZOS)
    d=ImageDraw.Draw(v)
    for a,e in enumerate(x['e']):
        line(d,e[max(0,t-32):t+1],C[a],4)
        # Only the current control phase can display a future path.
        cut=next((end for end,h,k in r['events']if end>t and h==a),n)
        prev=max([end for end,h,k in r['events']if end<=t]+[0])
        first=min([end for end,h,k in r['events']if end>t]+[n])
        if cut==first:dashed(d,e[t:cut+1],C[a])
        u,w=e[t]
        d.ellipse((u-7,w-7,u+7,w+7),fill=C[a],outline=DARK,width=3)
    u,w=x['obj'][t]
    d.ellipse((u-8,w-8,u+8,w+8),fill='#ffdc4c',outline=DARK,width=2)
    if t<=goal+5:marker(d,x['e'][side][goal])
    img.paste(v,(0,83))
    d=ImageDraw.Draw(img)
    d.text((21,9),LABEL[j],font=font(26),fill=LIGHT)
    d.text((21,48),f'◇  {SIDES[side]} · 第 {goal} 步'+(' 到达把手前' if side else ' 到达抬升位'),font=font(19),fill='#FF839D'if t<=goal else '#AABACB')
    d.text((615,16),f'{t+1:03d} / {n}',font=font(18),fill=LIGHT,anchor='ra')
    d.text((615,48),f'{seed} 号{NAMES[seed]} · 教师示范',font=font(17),fill='#B9C8D6',anchor='ra')
    for k,(name,desc)in enumerate([('grip','闭爪'),('pull','拉开'),('lift','抬起')]):
        step=r[name];left=17+206*k;right=left+193
        col=GREEN if t>=step else '#B7C4D1'
        d.rounded_rectangle((left,577,right,620),8,fill='#143D3D' if t>=step else '#183144')
        d.text((left+96,598),f'{desc}   {step}',font=font(21),fill=col,anchor='mm')
    d.line((18,636,620,636),fill='#355269',width=4)
    d.line((18,636,18+602*(t+1)/n,636),fill='#71dcea',width=5)
    for name in ['grip','pull','lift']:
        u=18+602*r[name]/n
        d.ellipse((u-5,631,u+5,641),fill=GREEN if t>=r[name]else '#DAE3EE')
    d.line((0,0,0,653),fill='#DFE6EB',width=2)
    return img
def encode(root,ff,seed,branches,mode):
    raw=mode!='marked'
    cam={'clean':0,'marked':0,'left':1,'right':2}[mode]
    size=(960,240)if raw else(1920,654)
    output=root/'video'/f'{seed}-{mode}.mp4'
    cmd=[ff,'-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','%dx%d'%size,'-r',str(FPS),'-i','-','-vcodec','libx264','-threads','5','-preset','veryfast','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(output)]
    child=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    rows=branches[0]['meta']['n']
    with child.stdin:
        for t in range(rows):
            if raw:child.stdin.write(np.concatenate([b['im'][t,cam]for b in branches],axis=1).tobytes())
            else:
                frame=Image.new('RGB',size)
                for j,b in enumerate(branches):frame.paste(panel(b,j,t,seed),(640*j,0))
                child.stdin.write(frame.tobytes())
    assert child.wait()==0
    child=subprocess.Popen([ff,'-v','error','-i',str(output),'-threads','3','-f','rawvideo','-pix_fmt','rgb24','-'],stdout=subprocess.PIPE)
    errors=[]
    for t in range(rows):
        b=child.stdout.read(size[0]*size[1]*3)
        im=Image.frombytes('RGB',size,b)
        if not raw:
            if t in [12,101,150,rows-1]:im.resize((1200,409)).save(root/'video'/f'{seed}-{t}.jpg',quality=95,subsampling=0)
            im=im.crop((0,83,1920,563)).resize((960,240),Image.Resampling.BOX)
        z=np.array(im).astype(float)
        errors.extend([np.abs(z[:,j*320:(j+1)*320]-x['im'][t,cam]).mean() for j,x in enumerate(branches)])
    assert not child.stdout.read(1)and child.wait()==0
    assert max(errors)<(7 if raw else 19),max(errors)
    return dict(frames=rows,sha256=hashlib.sha256(output.read_bytes()).hexdigest(),mae=round(float(np.mean(errors)),3),max_mae=round(float(max(errors)),3))
if __name__=='__main__':
    root=Path(sys.argv[1]);ff=sys.argv[2]
    (root/'video').mkdir(exist_ok=True)
    for seed in (map(int,sys.argv[3:])if len(sys.argv)>3 else NAMES):
        a=[load(root,seed,mode)for mode in MODES]
        assert len({b['meta']['n']for b in a})==1
        assert len({b['meta']['text']for b in a})==1
        assert all(np.array_equal(x['im'][0],a[0]['im'][0]) for x in a[1:])
        report=dict(seed=seed,name=NAMES[seed],fps=FPS,branches=[b['meta']for b in a])
        for mode in ['marked','clean','left','right']:
            report[mode]=encode(root,ff,seed,a,mode);print(seed,mode,report[mode],flush=True)
        (root/f'report-{seed}.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
