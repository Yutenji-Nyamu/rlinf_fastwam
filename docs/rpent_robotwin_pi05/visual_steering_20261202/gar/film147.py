"""Paired GAR review. Images are native observations, trails are measured at action rate.
Use case146.py's working directory, a directory containing heads147.zip, and a site root.
Set GAR_FFMPEG and GAR_FONT to an H.264-capable ffmpeg and a CJK font respectively.
"""
from pathlib import Path
from functools import lru_cache
from bisect import bisect_right
import os,sys,json,zipfile,io,subprocess,hashlib,time,math
import numpy as np
from PIL import Image,ImageFont,ImageDraw

G=Path(__file__).resolve().parent
W,H=1344,856
FPS=15
ink='#0b1825';block='#152738';light='#f7fafb';faint='#b7ccdc'
auto='#63deff';guard='#63edcc';orange='#ffb223';pink='#ff2e8b'
labels={'save':'救回','same':'均成功','loss':'新增失败','failed':'给点仍失败','miss':'未给点失败'}
routes={'release':'及时松爪','prevent':'提前防推','place':'放置纠偏','regrasp':'重新抓取','reaxis':'调整抓轴','review':'仅复查'}
parts={'clear_open':'张爪','full_open':'全开','clear_lip':'避开柜沿','center':'居中','lower':'下降','unload':'卸力',
       'approach_pick':'返回物品','clear':'撤手','approach_handle':'靠近把手','pick':'抓取','approach':'接近'}
objects={'订书机':[572,1214,1323,1097,563],'魔方':[1041,1965,1344],'咖啡盒':[1891,1702,1247],
 '香皂':[871,1490,1692,120,889,1272,1809,733,982,1604],'玩具车':[1856],'面包':[625],
 '牌盒':[8,61,201,857,1242,1681,1895,562,1176],'手机':[1519,1003],'鼠标':[929,1805]}
obj={n:k for k,v in objects.items()for n in v}
@lru_cache(None)
def font(size):
    return ImageFont.truetype(os.environ.get('GAR_FONT','C:/Windows/Fonts/msyhbd.ttc'),size)
def text(d,pos,s,size=20,color=light,anchor='lm'):
    d.text(pos,str(s),font=font(size),fill=color,anchor=anchor)
def segment(d,p,color,w):
    if len(p)>1:
        d.line(p,fill=ink,width=w+4,joint='curve')
        d.line(p,fill=color,width=w,joint='curve')
def mark(d,x,y,r=11):
    for radius,c in ((r+5,ink),(r+3,light),(r,pink)):
        d.polygon([(x-radius,y),(x,y-radius),(x+radius,y),(x,y+radius)],fill=c)

def frame_times(n,starts,goals,stops,focus,crits):
    times=sorted({*starts,*goals,*stops,*crits,focus,n,0})
    seq=[]
    for a,b in zip(times,times[1:]):
        step=2 if any(abs(a-t)<55 for t in (focus,*goals)) else (8 if a>max(goals or [focus])+95 and a>300 else 5)
        seq+=list(range(a,b,step))
    seq.append(n)
    line=[]
    for t in seq:
        hold=14 if t==n else 10 if t==focus else 6 if t in stops else 4 if t in goals else 2 if t in starts or t in crits else 0
        line += [t]*(1+hold)
    return line

def load(work):
    return (json.loads((work/'cases146.json').read_bytes()),json.loads((work/'view146.json').read_bytes()),
            dict(x.split('\t',1) for x in (G/'notes146.tsv').read_text(encoding='utf8').splitlines()if x))

def export(folder,tmp,site,row,stats,notes,preview=False,replace=False):
    key=row['id']
    out=site/'films'/f'{key}.mp4'
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists() and out.with_suffix('.json').exists() and not preview and not replace:return
    with zipfile.ZipFile(tmp/'heads147.zip')as h:
        proj=json.loads(h.read(f'{key}/pair.json'))
        times=proj['rgb']
        rgb=[{t:Image.frombytes('RGB',(320,240),h.read(f'{key}/{k}-{t}.rgb')).resize((640,480),Image.Resampling.LANCZOS)
              for t in times[k]} for k in (0,1)]
    events=row['events']
    typ=events[0]['route']if events else 'review'
    goals={s:(pt,xyz)for s,role,pt,xyz,offset in proj['goals']}
    for event in events:
        for j,g in enumerate(event['goals'],1):
            g['ordinal']=j
            if g['arm']:
                g['image_xy'],g['world']=goals[g['step']]
    n=[a['steps'] for a in row['modes'][:2]]
    assert n==[x[-1]for x in times]
    names=['自主','反应式']
    seed=row['seed'];end=max(n)
    extra={871:[144,145,150],1681:[41,42,100,112],1692:[242,254],1242:[100,400,412],1519:[220,222,225],1891:[225,233],572:[241,242]}
    focus=row['focus']
    starts=set(times[0]+times[1])
    interesting=[x for x in extra.get(seed,[])if 0<x<=end]
    slots=[g['step']for e in events for g in e['goals']if g['executed']]
    frames=frame_times(end,starts,slots,n,focus,interesting)
    meta=dict(id=key,weight=row['weight'],seed=seed,name=obj[seed],label=row['label'],kind=typ,
              focus=focus,common=row['common'],note=notes[key],outcomes=[x['ok']for x in row['modes'][:2]],
              n=n,events=events,review=row['reviews'],fps=FPS,frames=frames,rgb=times)
    col=[auto,guard]
    plate=Image.new('RGB',(W,H),ink);d=ImageDraw.Draw(plate)
    text(d,(24,33),f"GAR   /   {row['weight']}k     {seed}  {obj[seed]}",27)
    text(d,(1320,33),routes[typ]+'     ·     '+labels[row['label']],24,light,'rm')
    for k,x in enumerate((24,680)):
        d.rounded_rectangle((x,68,x+639,119),8,block)
        text(d,(x+16,93),names[k],24,col[k])
        text(d,(x+625,93),f"{n[k]} 步成功" if meta['outcomes'][k]else f"{n[k]} 步未完成",21,
             '#8ffbd5'if meta['outcomes'][k]else'#ffac8f','rm')
        d.rounded_rectangle((x,613,x+639,671),8,block)
    d.rounded_rectangle((24,684,1319,746),8,'#182c3e')
    segment(d,[(28,824),(60,824)],auto,6);text(d,(72,824),'自主 · 左手实测',18)
    segment(d,[(245,824),(277,824)],guard,6);text(d,(291,824),'反应式 · 左手实测',18)
    segment(d,[(484,824),(516,824)],orange,6);text(d,(530,824),'物品实测',18)
    mark(d,665,824,9);text(d,(687,824),'函数目标',18)
    text(d,(1316,824),'主相机按采集步切换，线条按实测动作更新',17,faint,'rm')
    # The unmarked autonomous column and each frame use the same camera calibration.
    series=[s['trace'] for s in stats[:2]]
    def at(t):
        result=plate.copy()
        draw=ImageDraw.Draw(result)
        active=next((e for e in reversed(events) if e['t']<=t<=e['limit']),None)
        final=events[-1] if events else None
        if final and t>final['limit'] and n[1]==final['limit']:active=final
        for k,x in enumerate((24,680)):
            u=min(t,n[k]);cap=times[k][bisect_right(times[k],u)-1]
            img=rgb[k][cap].copy()
            pen=ImageDraw.Draw(img)
            for which,tint in [('left_tcp_xyz',col[k]),('object_xyz',orange)]:
                group=[]
                for point in proj['paths'][k][which][max(0,u-78):u+1]:
                    if point is None:
                        segment(pen,group,tint,5);group=[]
                    else:group.append(tuple(round(m*2)for m in point))
                segment(pen,group,tint,5)
            # Show only real pose targets. Jaw values belong to the event strip below.
            if k and active:
                placed=[]
                for g in active['goals']:
                    if not g['arm'] or not g['image_xy']:continue
                    px,py=(round(v*2)for v in g['image_xy'])
                    ax=max(22,min(px+40 if px<360 else px-40,618))
                    ay=min(max(py-25,24),456)
                    while any(abs(ax-i)<42 and abs(ay-j)<40 for i,j in placed):
                        ay+=42
                        if ay>456:ay=34
                    placed.append((ax,ay))
                    segment(pen,[(px,py),(ax,ay)],pink,3)
                    mark(pen,px,py,9)
                    pen.ellipse((ax-16,ay-16,ax+16,ay+16),fill='#9c0049',outline='white',width=2)
                    text(pen,(ax,ay-1),g['ordinal'],19,'white','mm')
            result.paste(img,(x,126))
            status='终局' if u==n[k] else '头图'
            text(draw,(x+102+35*k,94),f'{status} {cap} 步',17,faint)
            a=series[k][max(0,u-1)]
            dist='—' if u==0 else f'{a[0]:.0f} mm'
            gap='—' if u==0 else f'{a[1]:.0f} mm'
            cmd='—' if u==0 else f'{a[4]:.1f}%'
            for off,lab,v in [(14,'距柜心',dist),(239,'手物距',gap),(441,'开爪令',cmd)]:
                text(draw,(x+off,642),lab,17,faint)
                text(draw,(x+off+63,642),v,21,light)
        if active:
            text(draw,(41,715),f"第 {active['t']} 步后  /  "+routes[active['route']],21,'#ffa7d1')
            for j,g in enumerate(active['goals']):
                x=320+j*249
                mark(draw,x,715,9)
                extra=' · 画外' if g['arm']and g['image_xy'] is None else ''
                s=f"{g['ordinal']}  {parts[g['role']]}  {g['step']}步"+extra
                if not g['arm']:s+=f"  {g['target'][0]*100:.0f}%"
                text(draw,(x+20,714),s,17 if len(s)>14 else 19,light if t<g['step'] else '#ffb7d9')
        else:
            state=('两路执行同一段动作' if t<=row['common'] else '本段由模型自主生成')
            if not events and t>=focus:state='预演未找到可用的恢复路径，未发出目标'
            if events and t<focus:state+=f"      首次引导在第 {focus} 步后"
            text(draw,(44,714),state,20,faint)
        text(draw,(24,775),f'动作   {t:03d} / {end}',20,light)
        draw.rounded_rectangle((228,771,1318,780),4,'#3c5469')
        pos=lambda s:228+int(1090*s/end)
        if t:draw.rounded_rectangle((228,771,pos(t),780),4,guard)
        for e in events:mark(draw,pos(e['t']),775,7)
        cursor=pos(t)
        draw.line((cursor,763,cursor,788),fill=light,width=4)
        return result
    if preview:
        for t in set([focus,min(focus+25,end),n[1],max(focus-20,0)]):
            at(t).save(tmp/f'still-{key}-{t}.png')
        return
    dest=out.with_suffix('.part.mp4')
    cmd=[os.environ.get('GAR_FFMPEG','ffmpeg'),'-nostdin','-v','error','-y','-threads','1','-filter_threads','1',
         '-f','rawvideo','-s',f'{W}x{H}','-pix_fmt','rgb24','-r',str(FPS),'-i','pipe:0','-an','-c:v','libx264','-threads','3',
         '-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE)as proc:
        old=-1
        with proc.stdin:
            for t in frames:
                if t!=old:data=at(t).tobytes()
                proc.stdin.write(data)
                old=t
        if proc.wait():raise RuntimeError(key)
    dest.replace(out)
    meta.update(size=out.stat().st_size,sha256=hashlib.sha256(out.read_bytes()).hexdigest())
    out.with_suffix('.json').write_text(json.dumps(meta,ensure_ascii=False,separators=(',',':')),encoding='utf8')
    print('film',key,len(frames),meta['size'],flush=True)

if __name__=='__main__':
    folder,tmp,site=map(Path,sys.argv[1:4])
    rows,vs,notes=load(folder)
    flags=sys.argv[4:]
    byid={a['id']:a for a in rows}
    chosen=[q for q in notes if not flags or q in flags or byid[q]['label']in flags or 'all'in flags]
    assert chosen
    for key in chosen:export(folder,tmp,site,byid[key],vs[key],notes,'--preview'in flags,'--replace'in flags)
