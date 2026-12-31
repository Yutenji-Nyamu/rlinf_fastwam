"""Quantify the effect of a new GAR draft using only two plans and the previous command."""
import json,sys
from pathlib import Path
import numpy as np
from statistics import median
W=Path(__file__).resolve().parent
H=W.parents[1]/'handoff182'
sys.path.insert(0,str(H/'astra187'))
from pack187 import pose

def changes(prev,now,edits,goals):
    """Positions are world metres at the finger midpoint. Slots are one based."""
    allowed={(g['slot'],g['offset'])for g in goals}
    out=[]
    for e in edits:
        hand=int(e['arm']=='right')
        i=e['slot']
        if e['target']!='xyz' or (i,hand*7)not in allowed:continue
        dst=np.asarray(e['values'])
        def get(a):return pose(hand,a[i-1].reshape(2,7)[hand])[0]
        before,after=get(prev),get(now)
        mm=lambda x:round(float(np.linalg.norm(x)*1000),1)
        out.append([i,hand,mm(before-dst),mm(after-dst),mm(after-before)])
    return out

def report(points):
    if not points:return ''
    def one(p):
        slot,hand,before,after,moved=p
        return f'{["左","右"][hand]}{slot}步 {before:g}→{after:g}'
    worst=max(points,key=lambda p:p[3])
    return ('与上次要求的位置误差，前稿→新稿，毫米。'+one(worst)+
        (f'，共{len(points)}处，{sum(p[3]<p[2]for p in points)}处变近'if len(points)>1 else '')+
        '。计划尚未执行。已重画只表示已生成，仍须判断是否更好。')

def read(f):return json.loads(f.read_bytes())
def audit(where):
    out=[]
    for d in sorted(where.glob('[0-4]-*-pi')):
        if not (d/'result.json').exists():continue
        case=read(d/'result.json')
        hist=case['history']
        for i,(a,b)in enumerate(zip(hist,hist[1:])):
            if a['start']!=b['start']:continue
            if a['answer']['decision']!='edit':continue
            def draft(j):return np.load(d/f'frame-{j:03d}.npy')
            pts=changes(draft(i),draft(i+1),a['answer']['edits'],a['commit']['goals'])
            if pts:
                out.append(dict(t=case['t'],s=case['seed'],success=bool(case['success']),start=a['start'],turn=i+2,
                 version=b['version'],next='original' if b['answer'].get('original')else b['answer']['decision'],
                 key=b['input'],points=pts,text=report(pts)))
    return out
if __name__=='__main__':
    base=H/'astra187/v2/serial187'
    for sub,fn in [('ten-mid-gar187-five-50000','before'),('contact188-6-18','after')]:
        a=audit(base/sub)
        (W/f'plan-gap-{fn}.json').write_text(json.dumps(a,ensure_ascii=False))
        print(fn,len(a),sum(len(r['points'])for r in a))
