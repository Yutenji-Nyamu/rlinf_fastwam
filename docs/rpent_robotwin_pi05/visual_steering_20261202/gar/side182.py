"""Two complete teaching sequences side by side, aligned to the same control clock."""
from render182 import font,line,dashed,marker,C,DARK,LIGHT,GREEN,FPS
from PIL import Image,ImageDraw
from pathlib import Path
import json,hashlib,subprocess,sys
import numpy as np

TITLE={1:('交接前 · 右腕向一侧转','交接前 · 右腕向另一侧转'),
       2:('较低路线','较高路线'),
       3:('左侧罐先到','右侧罐先到'),
       4:('先拿茶盒','先拿扫码器')}
def pixels(xyz,x,k):
    c=x['extrinsic'][k,0];P=x['intrinsic'][0]
    ray=(xyz@c[:3,:3].T+c[:3,-1])@P.T
    return np.clip((ray[:,:2]/ray[:,2:]+.5)*2,-5000,5000)
def load(root,t,j):
    p=root/'source'/f'{t}-{j}.npz'
    with np.load(p,allow_pickle=False)as f:
        x=dict(f)
    r=json.loads(str(x.pop('meta')))
    assert r['t']==t and r['success']and r['stable']
    w=x['w'];q=x['q'];n=r['n'];k=r['goal'];c=r['col']
    assert n==len(x['rgb'])==len(q)-1==len(w)-1
    assert len(x['act'])==len(x['extrinsic'])==n
    meta={a:r[a]for a in ['key','text','seed','n','goal','col','mode','events','common','spp']}
    meta.update(title=TITLE[t][j],joint_deg=np.round(np.rad2deg(q[k,c:c+6].astype(float)),2).tolist(),
                sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    if t==1:
        meta['value']='右腕目标  %+.1f°'%meta['joint_deg'][-1]
        meta['trace']=np.round(np.rad2deg(q[:,12].astype(float)),1).tolist()
        meta['unit']='°';meta['signal']='右腕角度'
    elif t==2:
        meta['trace']=np.round(100*(w[:,0,2].astype(float)-w[0,0,2]),1).tolist()
        meta['value']='目标时刻罐子抬升  %.1f cm'%meta['trace'][k]
        meta['unit']=' cm';meta['signal']='罐子抬升'
    else:
        if t==3:
            distance=np.linalg.norm(w[:,:2]-w[-1:,:2],axis=-1)
            times=[int(np.flatnonzero(distance[:,i]>.04)[-1])+1 for i in (0,1)]
            names=['左罐','右罐']
        else:
            times=[int(np.flatnonzero(w[:,i,2]-w[0,i,2]>.03)[0]) for i in (1,0)]
            names=['茶盒','扫码器']
        assert (times[0]<times[1])==(j==0)
        meta.update(times=times,names=names,value='  ·  '.join(f'{a}  第 {b} 步'for a,b in zip(names,times)))
    x['record']=meta
    return x
def goal_marker(d,p):
    # Never draw an unreachable point on a nearby pixel as though it were in view.
    u,v=map(float,p)
    if 0<=u<640 and 0<=v<480:
        marker(d,p)
        return
    pink='#fa235c'
    if v<0 or v>=480:
        y,sign=(5,1) if v<0 else (474,-1)
        x=min(579,max(61,round(u)))
        poly=[(x,y),(x-12,y+sign*17),(x+12,y+sign*17)]
        centre=(x,y+sign*34)
    else:
        x,sign=(5,1) if u<0 else(634,-1)
        y=min(450,max(30,round(v)))
        poly=[(x,y),(x+sign*17,y+12),(x+sign*17,y-12)]
        centre=(x+sign*62,y)
    d.polygon(poly,fill=pink,outline=DARK,width=2)
    x,y=centre
    d.rounded_rectangle((x-40,y-12,x+40,y+12),5,fill=DARK)
    d.text((x,y-1),'画外目标',fill='#ffcede',font=font(16),anchor='mm')

def view(x,t,s):
    r=x['record'];n=r['n'];idx=min(s,n-1)
    img=Image.fromarray(x['rgb'][idx,0]).resize((640,480),Image.Resampling.LANCZOS)
    d=ImageDraw.Draw(img)
    # Real wrist centres are projected with the current head camera.
    w=x['w']
    boundary=min([u for _,u,_ in r['events']if idx<u]+[n])
    for a in range(2):
        p=pixels(w[:,a-2,:3],x,idx)
        line(d,p[max(0,idx-24):idx+1],C[a],3)
        if any(u==boundary and c//7==a for _,u,c in r['events']):dashed(d,p[idx:boundary+1],C[a])
        u,v=p[idx]
        d.ellipse((u-6,v-6,u+6,v+6),fill=C[a],outline=DARK,width=3)
        if a==r['col']//7 and idx<=r['goal']+3:goal_marker(d,p[r['goal']])
    for j in range(1 if t<3 else 2):
        u,v=pixels(w[idx,j:j+1],x,idx)[0]
        d.ellipse((u-6,v-6,u+6,v+6),outline=DARK,fill='#FEE965',width=2)
    board=Image.new('RGB',(640,642),DARK)
    board.paste(img,(0,87));d=ImageDraw.Draw(board)
    d.text((22,10),r['title'],font=font(26),fill=LIGHT)
    d.text((22,49),r['value'],font=font(20),fill=GREEN)
    d.text((620,18),f'{idx+1} / {n} 帧',font=font(19),fill='#b7c9d9',anchor='ra')
    if t<=2:
        # Same range and zero for both paths. The diamond is requested, circle measured.
        low,high=(-16.,16.) if t==1 else (-2.,38.)
        pos=lambda val: int(round(307+269*max(0.,min(1.,(val-low)/(high-low)))))
        d.line((307,61,576,61),fill='#6890a9',width=2)
        for val in ((-15,0,15) if t==1 else (0,10,20,30)):
            x0=pos(val)
            d.line((x0,57,x0,65),fill='#adc8d9',width=1)
            d.text((x0,39),str(val),font=font(15),fill='#d3e4ed',anchor='ma')
        tx=pos(r['trace'][r['goal']]);px=pos(r['trace'][idx])
        d.polygon([(tx-8,61),(tx,53),(tx+8,61),(tx,69)],fill='#fc4066',outline='white')
        d.ellipse((px-5,56,px+5,66),fill=GREEN,outline=DARK,width=1)
    hand=['左手','右手'][r['col']//7]
    d.text((22,580),f'◇  {hand}目标 · 第 {r["goal"]} 步',font=font(18),fill='#FF93A9')
    if s>=n-1:signal='已完成，静置通过'
    elif t<3:signal=r['signal']+'  '+format(r['trace'][idx],'.1f')+r['unit']
    else:
        done=[m for m,u in zip(r['names'],r['times'])if u<=idx]
        signal='、'.join(done)+(' 到位'if t==3 else ' 抬起')if done else '两手准备'
    d.text((618,579),signal,font=font(19),fill=LIGHT,anchor='ra')
    d.rounded_rectangle((22,619,616,626),3,fill='#2C4056')
    d.rounded_rectangle((22,619,max(26,22+594*(idx+1)/n),626),3,fill=GREEN)
    return board
def encode(root,ff,t,rows,mode):
    k={'marked':0,'clean':0,'left':1,'right':2}[mode]
    size=(1280,642)if mode=='marked'else(640,240)
    out=root/'video'/f'{t}-{mode}.mp4';tmp=out.with_suffix('.tmp.mp4')
    n=max(len(x['rgb'])for x in rows)
    # Shorter side explicitly holds at its last available frame.
    cmd=[ff,'-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','%dx%d'%size,
        '-r',str(FPS),'-i','-','-vcodec','libx264','-threads','4','-preset','veryfast','-crf','16',
        '-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)]
    process=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    with process.stdin as pipe:
        for s in range(n):
            if mode=='marked':
                board=Image.new('RGB',size)
                for j,x in enumerate(rows):board.paste(view(x,t,s),(j*640,0))
                if s in [0,rows[0]['record']['goal'],n-1]:board.save(out.parent/f'{t}-{s}.jpg',quality=96)
                pipe.write(board.tobytes())
            else:
                pipe.write(np.concatenate([x['rgb'][min(s,len(x['rgb'])-1),k]for x in rows],axis=1).tobytes())
    assert process.wait()==0
    child=subprocess.Popen([ff,'-v','error','-i',str(tmp),'-f','rawvideo','-pix_fmt','rgb24','-'],stdout=subprocess.PIPE)
    errors=[]
    for s in range(n):
        im=Image.frombytes('RGB',size,child.stdout.read(size[0]*size[1]*3))
        if mode=='marked':im=im.crop((0,87,size[0],567)).resize((640,240),Image.Resampling.BOX)
        im=np.asarray(im,float)
        for j,x in enumerate(rows):
            truth=x['rgb'][min(s,len(x['rgb'])-1),k].astype(float)
            errors.append(np.mean(np.abs(im[:,j*320:(j+1)*320]-truth)))
    assert not child.stdout.read(1)and child.wait()==0
    assert max(errors)<(19 if mode=='marked'else 7),max(errors)
    tmp.replace(out)
    return dict(frames=n,sha256=hashlib.sha256(out.read_bytes()).hexdigest(),mae=round(float(np.mean(errors)),3))
def main(root,ff,tasklist):
    (root/'video').mkdir(exist_ok=True)
    for t in tasklist:
        rows=[load(root,t,j)for j in [0,1]]
        m=[x['record'] for x in rows]
        assert m[0]['seed']==m[1]['seed'] and m[0]['text']==m[1]['text'] and m[0]['goal']==m[1]['goal']
        assert np.array_equal(rows[0]['q'][0],rows[1]['q'][0]) and np.array_equal(rows[0]['w'][0],rows[1]['w'][0])
        same_prefix=min(r['common']for r in m)
        difference=[float(np.mean(np.abs(a.astype(float)-b)))for a,b in zip(rows[0]['rgb'][0],rows[1]['rgb'][0])]
        report=dict(teacher=True,fps=FPS,task=t,seed=m[0]['seed'],prefix=same_prefix,initial_pixel_mae=difference,records=m)
        for mode in ('marked','clean','left','right'):
            report[mode]=encode(root,ff,t,rows,mode)
        (root/f'task-{t}.json').write_text(json.dumps(report,ensure_ascii=False,indent=1),encoding='utf-8')
        print(t,[(r['n'],r['value'])for r in m],difference,flush=True)
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2],list(map(int,sys.argv[3:]))or list(TITLE))
