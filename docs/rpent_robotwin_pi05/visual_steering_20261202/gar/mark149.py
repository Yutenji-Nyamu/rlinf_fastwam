"""Same physics and markers as 148. Show the still-pending portion of only the currently issued proposal."""
from pathlib import Path
import json,sys,math,zipfile,concurrent.futures,hashlib
import mark148 as old
from bisect import bisect_right

def dash(d,points,color,width):
    # Dash in projected arc length. Ignore frame sampling density.
    pieces=[];phase=0.
    for (x,y),(X,Y) in zip(points,points[1:]):
        dx=X-x;dy=Y-y
        length=math.hypot(dx,dy)
        if length<.01:continue
        u=0.
        while u<length-1.e-6:
            on=phase<11
            v=min(length,u+(11 if on else 19)-phase)
            if on:
                pieces.append([(round(x+dx*w/length),round(y+dy*w/length))for w in (u,v)])
            phase+=(v-u)
            if phase>=19-.00001:phase=0.
            elif abs(phase-11)<.00001:phase=11.
            u=v
    for c,w in [(old.ink,width+3),(color,width)]:
        for segment in pieces:d.line(segment,fill=c,width=w)
    if not points:return
    x,y=map(round,points[-1])
    if 6<x<634 and 6<y<474 and math.dist(points[0],points[-1])>14:
        for c,w,r in ((old.ink,5,8),(color,3,7)):
            d.ellipse((x-r,y-r,x+r,y+r),outline=c,width=w)

def render(draw,track,tint,t,plans,starts):
    j=bisect_right(starts,t)-1
    part=plans[j]
    if t<part['end']:
        a=t-part['start']
        for k,name in ((1,'right_tcp_xyz'),(0,'left_tcp_xyz')):
            pts=[(x[k][0]*2,x[k][1]*2)for x in part['xy'][a:]]
            now=track[name][t]
            if now:pts.insert(0,old.pixels(now))
            if k and max(math.dist(x,pts[0])for x in pts)<9:continue
            dash(draw,pts,tint,3 if k else 5)
            if k and now:old.dot(draw,old.pixels(now),5,tint)
    old.tracks(draw,track,tint,t)

def make(site,films,heads,ff,forecast,keys):
    import inspect
    plans=json.loads(forecast.read_bytes())
    function=inspect.getsource(old.run)
    src="tracks(d,track,('#45daff','#2df0ad')[k],u)"
    assert function.count(src)==1
    function=function.replace(src,"render(d,track,('#45daff','#2df0ad')[k],u,plans[key][k],starts[key][k])")
    function=function.replace('dict(id=key,edge_v1','dict(id=key,forecast149=True,edge_v1')
    starts={key:[[a['start']for a in records]for records in both] for key,both in plans.items()}
    ctx=dict(vars(old),render=render,plans=plans,starts=starts)
    exec(compile(function,'marked149','exec'),ctx)
    def one(k):
        with zipfile.ZipFile(heads)as z:
            meta=json.loads(z.read(k+'/pair.json'))
            assert all(s==meta['rgb'][j][:-1]for j,s in enumerate(starts[k]))
            assert all(m['end']==e and len(m['xy'])==50 for side,times in zip(plans[k],meta['rgb']) for m,e in zip(side,times[1:]))
            ctx['run'](k,site,films,ff,z)
    with concurrent.futures.ThreadPoolExecutor(3)as tp:list(tp.map(one,keys or list(plans)))
if __name__=='__main__':make(*map(Path,sys.argv[1:6]),sys.argv[6:])
