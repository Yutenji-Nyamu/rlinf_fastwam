"""Measure the visible top surface near a planned grip, without any object coordinates or labels."""
import numpy as np
def points(depth,K,E):
    y,x=np.nonzero(np.isfinite(depth)&(depth>.1)&(depth<2.0))
    z=depth[y,x]
    cam=(np.c_[x+.5,y+.5,np.ones_like(z)]@np.linalg.inv(K).T)*z[:,None]
    return (cam-E[:3,3])@E[:3,:3]
def top(xyz,guess):
    near=np.linalg.norm(xyz[:,:2]-guess[None,:2],axis=1)
    ring=xyz[(near>=.053)&(near<=.09),2]
    if len(ring)<60:return
    table=np.median(ring)
    if np.mean(abs(ring-table)<.008)<.45:return
    body=xyz[(near<.054)&(xyz[:,2]>table+.014)&(xyz[:,2]<table+.18)]
    if len(body)<80:return
    z=np.percentile(body[:,2],98)
    if not .028<z-table<.155:return
    roof=body[body[:,2]>z-.003]
    if len(roof)<32:return
    left,right=np.percentile(roof[:,:2],[1,99],axis=0)
    if min(right-left)<.019 or max(right-left)>.089:return
    center=(left+right)*.5
    if np.linalg.norm(center-guess[:2])>.039:return
    return center,float(table),float(z)
def estimate(draft,xyz,task):
    from pack187 import pose
    rows=[]
    for side in range(2):
        q=draft[:,side*7:side*7+7]
        k=np.flatnonzero((q[:-1,6]>.45)&(q[1:,6]<=.45))+1
        if not len(k)or k[0]>100 or task==1 and side:continue
        j=int(k[0]);p=pose(side,q[j])[0]
        result=top(xyz,p)
        if result is None:continue
        center,table,high=result
        delta=center-p[:2]
        dist=float(np.linalg.norm(delta)*1000)
        rows.append(dict(arm=['left','right'][side],slot=j+1,closing=p.tolist(),center=center.tolist(),base=table,rim=high,mm=round(dist,1)))
    return rows
def measure(cam,K,E,draft,t):
    k=cam.static_camera_name.index('head_camera')
    depth=-cam.static_camera_list[k].get_picture('Position')[:,:,2]
    return estimate(draft,points(depth,K,E),t)
def cylinder(rows):
    # Follow 182's bounded vertical correction. Estimate support and height from the current depth only.
    if len(rows)!=1:return ''
    r=rows[0]
    h=r['rim']-r['base']
    if not (.07<h<.13 and r['mm']>=10):return ''
    x,y=r['center']
    z=max(r['closing'][2]-.013,r['base']+.38*h)
    j=r['slot']
    hold=f'第{j+13}步 opening=0'
    if r['mm']>=15:hold=f'第{j+5}步再给同一 xyz，'+hold
    return (f"头部深度显示 {r['arm']} 手抓点偏心 {r['mm']:.0f} 毫米，落在罐身轮廓内仍可能从边上滑走。"
            f"这是明确偏心，先 edit 此手，第{j}步 xyz=[{x:.4f},{y:.4f},{z:.4f}]，{hold}。"
            "保留另一手。重画后抓点改善就执行至刚提起，再看罐是否随手。")
def tip(rows,t):
    if not rows:return ''
    # No characterisation of the success or failure of any plan. Report current observations only.
    data=[]
    for r in rows:
        p=r['closing'];x,y=r['center']
        if r['mm']<10:continue
        z=p[2] if t==1 else max(r['base']+.024,min(p[2],r['base']+.04))
        data.append(f"{r['arm']} 第{r['slot']}步闭合，指垫距可见顶面中心线约{r['mm']:.0f}毫米，建议中心 ({x:.3f},{y:.3f},{z:.3f}) 米")
    if not data:return ''
    return '头部深度测量。'+'。'.join(data)+'。若图像也表明偏边，开局用 edit 仅给该手闭合时的 xyz 和约 13 步后 opening=0。一次重画后抓点改善就保留，不改另一手。'
