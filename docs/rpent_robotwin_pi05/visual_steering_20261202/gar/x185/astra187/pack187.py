"""Blind sequential review from trusted 50k and 180k tapes. No future RGB or outcome enters a request."""
from pathlib import Path
import base64, hashlib, io, json, os, sys, time, tempfile
import numpy as np
from PIL import Image,ImageDraw
HERE=Path(__file__).resolve().parent
H=HERE.parent
M=H.parent/'review146'
sys.path[:0]=[str(M/'baseline183'),str(M/'five182'),str(M/'xlong186')]
from arm183 import load,matrix
import review185 as rv
from tools183 import TOOL,observe,measured
P=H/'poolplus186/full/x186'
F=P/'eval/step-050000/scores'
PI=H/'joint/scores/180000'
CKPT={'pi':'c2d99248a76653a7852ce88008757ca48e0f73ee5362eff279f8d5fb1964e27e','x':'d5fcac4287d8b7639108054dfb09bb6bf02a4a6a9323f56265034c53f88400c1'}
ARMS=load(P/'kinematics.npz')
def read(p):return json.loads(p.read_bytes())
def put(p,j):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(j,ensure_ascii=False,allow_nan=False));tmp.replace(p)
def png(rgb):
    buf=io.BytesIO();Image.fromarray(rgb).save(buf,format='PNG',compress_level=1)
    return base64.b64encode(buf.getvalue()).decode()
def pose(k,q):
    if len(q)==7:return observe(ARMS[k],q)
    assert len(q)==8
    r=matrix(q[3:7])
    return q[:3]+TOOL*r[:,0],r,float(q[7]>0)
def uvmap(points,K,E):
    flat=points.reshape(-1,3)
    proj=np.c_[flat,np.ones(len(flat))]@E[:3].T@K.T
    return np.divide(proj[:,:2],proj[:,2:3],where=proj[:,2:3]>.01,out=np.full_like(proj[:,:2],-1.)).reshape(*points.shape[:-1],2)
def plot(rgb,uv,bars,events,target):
    if not np.any((uv==-1).all(axis=-1)) and not np.any((bars==-1).all(axis=-1)):
        return rv.overlay(rgb,uv,bars,events,target)
    im=Image.fromarray(rgb).resize((640,480),Image.Resampling.BILINEAR)
    draw=ImageDraw.Draw(im)
    for hand,color in enumerate(rv.COLORS):
        for i in range(1,len(uv)):
            segment=uv[i-1:i+1,hand]
            if np.any((segment==-1).all(axis=-1)):continue
            draw.line([tuple(map(int,q)) for q in np.rint(2*segment)],fill=color,width=3)
            if not i%20:
                x,y=2*segment[-1]
                draw.ellipse((x-4,y-4,x+4,y+4),fill=color)
        for i,state in events[hand]:
            if (uv[i,hand]==-1).all() or np.any((bars[i,hand]==-1).all(axis=-1)):continue
            draw.line([tuple(map(int,q)) for q in np.rint(2*bars[i,hand])],fill=color,width=3)
            draw.text(tuple(2*uv[i,hand]),f'{state}{i}',fill=color,stroke_width=1,stroke_fill='black')
    im.save(target)

def frame(text,t,limit,rgb,state,draft,intr,extr,prior='',issue=None,version=1):
    assert draft.shape in ((160,14),(160,16)) and np.isfinite(draft).all()
    assert state.shape==(40,) and rgb.shape==(3,240,320,3)
    current=[measured(tcp,gap)for tcp,gap in zip(state[26:].reshape(2,7),state[[6,13]])]
    fk_err=max(np.linalg.norm(a.compute(q,TOOL)[0]-p[0])for a,q,p in zip(ARMS,state[14:26].reshape(2,6),current))
    assert fk_err<.002, fk_err
    poses=[current]+[[pose(i,q)for i,q in enumerate(line.reshape(2,-1))]for line in draft]
    xyz,rot,grip=[np.array([[p[z]for p in pair]for pair in poses])for z in range(3)]
    uv=uvmap(xyz,intr[0],extr[0])
    bars=uvmap(xyz[:,:,None]+rot[:,:,None,:,1]*np.array([-.035,.035])[:,None],intr[0],extr[0])
    events=[];slots={1,*range(20,161,20)}
    for i in range(2):
        closed=grip[:,i]<.5
        ids=np.flatnonzero(closed[1:]!=closed[:-1])+1
        events.append([(int(j),'C' if closed[j]else 'O')for j in ids])
        slots.update([int(xyz[1:,i,2].argmin())+1,int(xyz[1:,i,2].argmax())+1])
        for j in ids:slots.update(int(s)for s in (j-6,j,j+6)if 1<=s<=160)
    with tempfile.TemporaryDirectory()as d:
        target=Path(d)/'draft.png'
        plot(rgb[0],uv,bars,events,target)
        images=[png(arr)for arr in rgb]+[base64.b64encode(target.read_bytes()).decode()]
    header=f'Task: {text}\nExecuted {t} commands. Remaining budget {limit-t}. Draft v{version}. Crossings left/right {json.dumps(events)}.\nRows are [slot, left, right]. Slot 0 is observed. Other rows are predictions. Pixels use original head resolution 320 x 240. Bars show direction only.\n'
    rows=[[k,*[rv.row('fast',poses[k][h],uv[k,h])for h in range(2)]]for k in [0]+sorted(slots)]
    table=header+('Pixels -1,-1 mean behind camera.\n' if (uv==-1).all(axis=-1).any() else '')+'\n'.join(json.dumps(r,separators=(',',':'))for r in rows)
    return dict(images=images,context=rv.COMMON.replace('v1',f'v{version}'),plan=table,prior=prior,issue=issue,version=version),float(fk_err)

def enumerate_cases():
    pairs=[read(F/f'core-{i}.json')['rows']for i in range(5)]
    assert all(len(q)==len(set(r['seed']for r in q))==48 for q in pairs)
    for j in range(48):
        for t in range(5):
            seed=pairs[t][j]['seed']
            for side in (('pi','x')if (j+t)%2==0 else ('x','pi')):
                yield t,seed,side

def keyed(t,seed,side):
    return f'{t}-{seed}-{side}'

def prepare(t,seed,side):
    d=(PI if side=='pi'else F/'autonomous')/str(t)/'5'/str(seed)
    out=HERE/'packets'/keyed(t,seed,side);out.mkdir(parents=True,exist_ok=True)
    if (out/'manifest.json').exists():return read(out/'manifest.json')
    a=read(d/'result.json')
    assert a['seed']==seed and a['complete'] and a['checkpoint']==CKPT[side]
    frames=[]
    with np.load(d/'tape.npz')as z:
        imgs=z['images'];acts=z['raw'];states=z['states'];cmd=z['commands'];intr=z['intrinsic'];extr=z['extrinsic']
        for j,c in enumerate(a['calls']):
            t0,end=c['start'],c['end'];k=c['raw'][0]
            req=a['events'][k]['request']
            assert t0==j*160 and req['task']==a['task'] and req['seed']==seed and req['call']==j+1
            assert req['gar']['channel']==5 and not req['gar']['goals'] and req['gar']['phase']=='proposal'
            assert req['noise_seed']==int.from_bytes(hashlib.sha256(f"{a['task']}:{seed}:{j+1}".encode()).digest()[:8],'big')%(2**63-1)
            act=acts[k]
            img=imgs[j];s=states[t0]
            package,err=frame(a['text'],t0,a['limit'],img,s,act,intr[j],extr[j])
            filename=out/f'view-{j}.json';put(filename,package)
            exact=end==min(t0+160,a['steps']) and np.array_equal(act[:end-t0],cmd[t0:end]) and not c['decision']['gar']['goals']
            frames.append(dict(slot=j+1,sha256=hashlib.sha256(filename.read_bytes()).hexdigest(),raw=k,noise=req['noise_seed'],frame=hashlib.sha256(img.tobytes()).hexdigest(),start=t0,end=end,exact=exact,err=err))
            if not exact:break
    complete=len(frames)==len(a['calls']) and frames[-1]['exact']
    manifest=dict(t=t,seed=seed,policy=side,ckpt=a['checkpoint'],frames=frames,complete=complete)
    put(out/'manifest.json',manifest)
    return manifest

if __name__=='__main__':
    runs=[]
    for t,seed,side in enumerate_cases():
        m=prepare(t,seed,side)
        runs.append(m)
        print(len(runs),keyed(t,seed,side),len(m['frames']),m['complete'],flush=True)
    put(HERE/'bank.json',runs)
