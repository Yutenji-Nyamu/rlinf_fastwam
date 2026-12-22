"""Mark native pairs offline. Never re-time frames, interpolate images, or invent spatial goals for a jaw."""
from pathlib import Path
import numpy as np,json,os,zipfile,subprocess,sys,hashlib
from PIL import Image,ImageDraw,ImageFont
digits=ImageFont.load_default(size=19)
HERE=Path(__file__).resolve().parent
ink='#081d2d'
magenta='#ff2261'
def line(d,xy,c,w):
    if len(xy)<2:return
    d.line(xy,fill=ink,width=w+3,joint='curve')
    d.line(xy,fill=c,width=w,joint='curve')
def pixels(p):
    return tuple(round(2*x)for x in p)
def dot(d,pt,r,c):
    x,y=pt
    d.ellipse((x-r,y-r,x+r,y+r),outline=ink,fill=c,width=2)
def tracks(d,track,tint,u):
    for name,c,width in [('left_tcp_xyz',tint,5),('object_xyz','#ffb21e',4)]:
        seq=[]
        for x in track[name][max(0,u-46):u+1]:
            if x is not None:seq.append(pixels(x));continue
            line(d,seq,c,width);seq=[]
        line(d,seq,c,width)
        if seq:dot(d,seq[-1],5,c)
def goal(d,xy):
    x,y=pixels(xy)
    for r,c in [(12,ink),(10,'white'),(8,magenta)]:
        d.polygon([(x-r,y),(x,y-r),(x+r,y),(x,y+r)],fill=c)
def openjaw(d,xy):
    # A symmetric jaw sign at the measured TCP, NOT a spatial target.
    x,y=pixels(xy)
    for side in (-1,1):
        u=x+side*22
        line(d,[(u-side*6,y-11),(u,y-11),(u,y+11),(u-side*6,y+11)],'#ff5ba1',5)
def ordinal(d,p,number,placed):
    x,y=p
    sign=1 if x<320 else -1
    def locations():
        for r in (45,76,111):
            for dy in (-28,29,0,-61,62):
                for dx in (sign*r,-sign*r):
                    u,v=x+dx,y+dy
                    if 17<=u<=622 and 17<=v<=462 and all((u-a)**2+(v-b)**2>34**2 for a,b,_ in placed):
                        yield u,v
    def clear(q):
        u,v=q
        for a,b,_ in placed:
            t=min(1,max(0,((a-x)*(u-x)+(b-y)*(v-y))/((u-x)**2+(v-y)**2)))
            if (x+t*(u-x)-a)**2+(y+t*(v-y)-b)**2<18**2:return False
        return True
    u,v=next(filter(clear,locations()),next(locations()))
    placed.append((u,v,number))
    line(d,[(x,y),(u,v)],'#ff4583',2)
def badge(d,u,v,number):
    d.ellipse((u-14,v-14,u+14,v+14),fill='#9c0049',outline='white',width=2)
    d.text((u,v-1),str(number),fill='white',font=digits,anchor='mm')
def edge(d,xy,used,number,placed,jaw=False):
    # Direction only. Keep the arrow entirely in the reactive half of the comparison.
    x,y=pixels(xy)
    delta=np.array([x-320,y-240],float)
    delta/=max(1.,np.linalg.norm(delta))
    a,b=delta
    pos=np.array([320.,240.])+delta*min(302/max(abs(a),1e-6),222/max(abs(b),1e-6))
    perp=np.array([-b,a])
    for off in [0,32,-32,64,-64,96,-96]:
        loc=pos+off*perp
        if np.all((loc>14)&(loc<[625,465])) and all(np.linalg.norm(loc-old)>27 for old in used):break
    used.append(loc)
    ordinal(d,tuple(np.rint(loc).astype(int)),number,placed)
    for w,c in [(14,ink),(11,'white'),(9,magenta)]:
        d.polygon([tuple(np.rint(pt).astype(int)) for pt in [loc+w*delta,loc-w*delta+w*perp,loc-w*delta-w*perp]],fill=c)
    if jaw:openjaw(d,tuple((loc-42*delta)/2))
def hints(d,t,u,events,path,extra):
    used=[];placed=[]
    # At a replan boundary the current image is the new observation.
    # Only the new plan should be visible, including when two windows touch.
    for e in reversed(events):
        if not e['t']<=t<=max(e['limit'],e['t']+22):continue
        if t<=e['limit']:
            for a in e['goals']:
                if not a['arm'] or not a['executed']:continue
                if a.get('image_xy'):
                    ordinal(d,pixels(a['image_xy']),a['ordinal'],placed)
                    goal(d,a['image_xy'])
                else:edge(d,extra['pose'][str(a['step'])],used,a['ordinal'],placed)
        for a in e['goals']:
            if a['arm'] or not a['executed'] or a['offset']!=6 or a['target'][0]<.8:continue
            if max(e['t'],a['step']-12)<=t<=a['step']+20:
                xy=path['left_tcp_xyz'][min(u,a['step'])]
                if xy:
                    x,y=pixels(xy)
                    ordinal(d,(x+(-22 if x>320 else 22),y),a['ordinal'],placed)
                    openjaw(d,xy)
                else:edge(d,extra['jaw'][str(min(u,a['step']))],used,a['ordinal'],placed,True)
        break
    for item in placed:badge(d,*item)
    return [(u,v) for u,v,_ in placed]
def run(key,site,src,ff,z):
    f=site/('clean-'+key+'.mp4')
    if not f.exists() or not f.with_suffix('.json').exists():return
    out=site/('marked-'+key+'.mp4')
    plan=json.loads((src/(key+'.json')).read_bytes())
    touching=any(a['limit']>=b['t'] for a,b in zip(plan['events'],plan['events'][1:]))
    if out.exists() and out.with_suffix('.json').exists():
        prev=json.loads(out.with_suffix('.json').read_bytes())
        if prev.get('badge_front') and (not touching or prev.get('exclusive')):return
    extra=json.loads((HERE/'edge148.json').read_bytes())[key]
    probe=json.loads(f.with_suffix('.json').read_bytes())
    proj=json.loads(z.read(key+'/pair.json'))
    assert probe['id']==plan['id']==proj['id']==key
    assert [s['n']for s in probe['sides']]==plan['n']
    assert [s['success'] for s in probe['sides']]==plan['outcomes']
    assert probe['sha256']==hashlib.sha256(f.read_bytes()).hexdigest()
    n=max(plan['n'])+1
    assert probe['frames']==n and probe['fps']==25
    for k,m in enumerate(probe['sides']):
        assert len(proj['paths'][k]['object_xyz'])==m['frames']==m['n']+1
        assert m['maximum']<1.e-5 and m['compared']==28*m['n']
    cmd=[ff,'-loglevel','error','-nostdin','-threads','2']
    srcpipe=subprocess.Popen(cmd+['-i',str(f),'-f','rawvideo','-pix_fmt','rgb24','-'],stdout=subprocess.PIPE)
    temp=out.with_suffix('.part.mp4')
    encoder=subprocess.Popen(cmd+['-f','rawvideo','-pix_fmt','rgb24','-s','1280x480','-framerate','25','-i','-','-an',
        '-c:v','libx264','-crf','14','-pix_fmt','yuv420p','-threads','3','-preset','veryfast','-g','25','-movflags','+faststart','-y',str(temp)],stdin=subprocess.PIPE)
    errors=[];holds=[];common=[];identical=[0,0];previous=[None,None]
    try:
        for t in range(n):
            pix=srcpipe.stdout.read(640*240*3)
            assert len(pix)==640*240*3
            raw=np.frombuffer(pix,np.uint8).reshape(240,640,3)
            frame=Image.new('RGB',(1280,480))
            if t<=plan['common']:
                common.append(float(np.abs(raw[:,:320].astype('i2')-raw[:,320:]).mean()))
            for k in (0,1):
                u=min(t,plan['n'][k]);side=raw[:,320*k:320*k+320]
                if t in proj['rgb'][k]:
                    gt=np.frombuffer(z.read(f'{key}/{k}-{t}.rgb'),np.uint8).reshape(side.shape)
                    errors.append(float(abs(gt.astype('i2')-side).mean()))
                if t==u:
                    if t>0 and np.array_equal(previous[k],side):identical[k]+=1
                    previous[k]=side.copy()
                elif t%10==0:holds.append(float(abs(previous[k].astype('i2')-side).mean()))
                im=Image.fromarray(side).resize((640,480),Image.Resampling.BICUBIC)
                d=ImageDraw.Draw(im)
                track=proj['paths'][k]
                tracks(d,track,('#45daff','#2df0ad')[k],u)
                if k:hints(d,t,u,plan['events'],track,extra)
                frame.paste(im,(k*640,0))
            encoder.stdin.write(frame.tobytes())
        assert srcpipe.stdout.read(1)==b''
    finally:
        srcpipe.stdout.close()
        encoder.stdin.close()
        a,b=srcpipe.wait(),encoder.wait()
    assert a==b==0 and max(errors)<6 and max(common)<4 and max(holds,default=0)<2,(key,a,b,max(errors),max(common),max(holds,default=0))
    temp.replace(out)
    info=dict(id=key,edge_v1=True,numbered=True,exclusive=True,badge_front=True,frames=n,checked=len(errors),max_mae=max(errors),common_max_mae=max(common),terminal_max_mae=max(holds,default=0),
              repeats=identical,sha256=hashlib.sha256(out.read_bytes()).hexdigest(),bytes=out.stat().st_size)
    out.with_suffix('.json').write_text(json.dumps(info,indent=1),encoding='utf8')
    print(key,len(errors),max(errors),identical,flush=True)
if __name__=='__main__':
    import concurrent.futures
    site,src,project,ff=sys.argv[1:5]
    def one(k):
        with zipfile.ZipFile(project)as z:run(k,Path(site),Path(src),ff,z)
    with concurrent.futures.ThreadPoolExecutor(3)as workers:
        list(workers.map(one,sys.argv[5:] or json.loads((HERE/'films148.json').read_bytes())))
