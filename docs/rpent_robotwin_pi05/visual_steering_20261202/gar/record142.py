"""GAR evaluation sidecars. Only postprocess previously captured RGB and simulator traces."""
import json
import os
from pathlib import Path
import subprocess
import time
from functools import lru_cache

WIDTH,HEIGHT,FPS,STRIDE=960,392,5,10


def attach(path):
    """Called after staging episode119.py. Keep the exact original result time and physics."""
    path=Path(path)
    src=path.read_text()
    old='        save(self.out/name,dict(seed=self.seed,'
    new=('        from record142 import finish as finish142\n'
         '        finish142(self.out/name,final,save,dict(seed=self.seed,')
    if src.count(new)==1:
        return
    if src.count(old)!=1 or src.count('        final,_=self.observe()')!=1:
        raise ValueError('Expected the native terminal observation and result writer')
    replaced=src.replace(old,new)
    compile(replaced,str(path),'exec')
    path.write_text(replaced)


def load(path):
    return json.loads(path.read_bytes())


def arrays(path,**values):
    import numpy as np
    tmp=path.with_suffix('.npz.tmp')
    with tmp.open('wb') as stream:
        np.savez_compressed(stream,**values)
    tmp.replace(path)


def write_json(path,data):
    tmp=path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(data,allow_nan=False,separators=(',',':')))
    tmp.replace(path)


def finish(path,final,save,result):
    """Upstream already observed and judged this trial. Keep the native success marker last."""
    import numpy as np
    case=path.parent
    views=final['views']
    arrays(case/'terminal142.npz',head=views['head']['rgb'],
           wrists=np.stack([views[k]['rgb'] for k in ('left_wrist','right_wrist')]))
    export(case,result=result)
    save(path,result)


@lru_cache(maxsize=8)
def font(size):
    from PIL import ImageFont
    return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',size)


def encode(path,frames,fps):
    import numpy as np
    tmp=path.with_suffix('.partial.mp4')
    cmd=['/usr/bin/ffmpeg','-nostdin','-hide_banner','-loglevel','error','-y',
         '-filter_threads','1','-f','rawvideo','-pix_fmt','rgb24','-s',f'{WIDTH}x{HEIGHT}',
         '-r',str(fps),'-i','pipe:0','-an','-c:v','libx264','-threads','1','-preset','veryfast',
         '-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)]
    env=dict(PATH='/usr/bin:/bin',LC_ALL='C',CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1')
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,env=env) as p:
        with p.stdin:
            for frame in frames:
                pixels=np.asarray(frame,dtype=np.uint8)
                if pixels.shape!=(HEIGHT,WIDTH,3):
                    raise ValueError('Unexpected video dimensions')
                p.stdin.write(pixels)
        if p.wait():
            raise RuntimeError('H264 encoding failed')
    tmp.replace(path)


def project(camera,xyz):
    import numpy as np
    a=np.column_stack([xyz,np.ones(len(xyz))])
    q=a@np.asarray(camera['extrinsic_cv'])[:3].T@np.asarray(camera['intrinsic_K']).T
    uv=q[:,:2]/np.maximum(q[:,2:3],1e-9)
    return [tuple(map(int,np.rint(p))) if z>0 and 0<=p[0]<320 and 0<=p[1]<240 else None
            for p,z in zip(uv,q[:,2])]


def panel(head,wrists,seed,steps,rgb_step,trace_step,phase,notes,paths,done=None,*,dense=False):
    from PIL import Image,ImageDraw
    bg='#0c1826'
    white='#f3f6fa'
    blue='#52d7ff'
    amber='#ffb44e'
    green='#7bff9e'
    canvas=Image.new('RGB',(WIDTH,HEIGHT),bg)
    image=Image.fromarray(head).copy()
    pen=ImageDraw.Draw(image)
    for points,color in zip(paths,(blue,amber,green)):
        for a,b in zip(points,points[1:]):
            if a and b:
                pen.line([a,b],color,width=2)
        if points and points[-1]:
            x,y=points[-1]
            pen.ellipse((x-4,y-4,x+4,y+4),fill=color,outline=bg,width=1)
    canvas.paste(image,(0,68))
    if wrists is not None:
        for i,view in enumerate(wrists,1):
            canvas.paste(Image.fromarray(view),(320*i,68))
    d=ImageDraw.Draw(canvas)
    def text(x,y,msg,size=16,color=white):
        d.text((x,y),msg,font=font(size),fill=color)
    text(12,7,f'GAR   /   {seed}     {phase}',20)
    text(528,9,f'RGB @ {rgb_step:03d}      measured to {trace_step:03d} / {steps:03d}',17)
    for i,label in enumerate(('Head','Left wrist','Right wrist')):
        text(320*i+12,42,label)
        if i and wrists is None:
            text(320*i+32,174,'No archived terminal RGB',16,'#a3b1c4')
    text(11,315,'Left TCP',15,blue)
    text(105,315,'Right TCP',15,amber)
    text(209,315,'Object',15,green)
    text(335,315,'Native replay RGB' if dense else 'Camera frames at model calls + terminal',15,'#b4c2d4')
    if done is not None:
        text(828,313,'SUCCESS' if done else 'FAILED',18,green if done else '#ff8788')
    text(12,342,notes[:108],16)
    d.rectangle((12,376,948,381),fill='#34465a')
    d.rectangle((12,376,12+int(936*trace_step/max(steps,1)),381),fill=blue)
    return canvas


def compact(case,result):
    import numpy as np
    case=Path(case)
    init=load(case/'initial.json')
    chunks=[json.loads(line) for line in (case/'chunks.jsonl').read_text().splitlines() if line.strip()]
    # A retry of a failed launch may have appended a fresh rollout to the same log.
    chunks=chunks[-int(result['calls']):]
    n=int(result['steps'])
    if int(init['seed'])!=int(result['seed']) or len(chunks)!=result['calls']:
        raise ValueError('Episode metadata mismatch')
    with np.load(case/'scorer.npz',allow_pickle=False) as data:
        gt=data['step_xyz_tcp_grip_qpos']
    if gt.shape!=(n,29) or not np.array_equal(gt[:,0],np.arange(1,n+1)):
        raise ValueError('Missing measured steps')
    actions=np.empty((n,14),dtype=np.float64)
    guide=np.zeros_like(actions)
    known=np.zeros_like(actions,dtype=bool)
    mark=0
    rgb=[]
    for row in chunks:
        start,end=int(row['start']),int(row['end'])
        if start!=mark or not 0<end-start<=50 or end>n:
            raise ValueError('Non-contiguous action history')
        with np.load(case/f'input-{start:04d}.npz',allow_pickle=False) as data:
            actions[start:end]=data['actions'][:end-start]
            rgb.append((data['model_head'],data['wrists']))
        for g in (row.get('gar') or {}).get('goals',[]):
            pos=start+int(g['slot'])-1
            if pos>=end:
                continue
            off=int(g['offset'])
            if pos<start or not 0<=off<off+len(g['values'])<=14:
                raise ValueError('Invalid guidance coordinates')
            sl=slice(off,off+len(g['values']))
            guide[pos,sl]=g['values']
            known[pos,sl]=True
        mark=end
    if mark!=n or not np.isfinite(actions).all():
        raise ValueError('Incomplete action trace')
    if (case/'terminal142.npz').exists():
        with np.load(case/'terminal142.npz',allow_pickle=False) as f:
            rgb.append((f['head'],f['wrists']))
    else:
        from PIL import Image
        rgb.append((np.asarray(Image.open(case/'final.png').convert('RGB')),None))
    traces=dict(step=gt[:,0].astype(np.int32),issued14=actions,
                guide14=guide,known14=known,object_xyz=gt[:,1:4],drawer_xyz=gt[:,4:7],
                handle_xyz=gt[:,4:7]+np.asarray(init['handle_relative']),
                left_tcp_xyz=gt[:,7:10],right_tcp_xyz=gt[:,10:13],grip=gt[:,13:15],
                qpos_target14=gt[:,15:29])
    return init,chunks,rgb,traces


def export(case,result=None,dst=None):
    import numpy as np
    start=time.monotonic()
    case=Path(case)
    out=Path(dst) if dst else case
    out.mkdir(exist_ok=True,parents=True)
    result=load(case/'result.json') if result is None else result
    init,chunks,rgb,traces=compact(case,result)
    arrays(out/'executed142.npz',**traces)
    n=int(result['steps'])
    seed=int(init['seed'])
    points=[project(init['camera'],np.vstack([v,traces[k]])) for v,k in [
        (init['tcp']['left'],'left_tcp_xyz'),(init['tcp']['right'],'right_tcp_xyz'),
        (init['xyz'][0],'object_xyz')]]
    samples=[]
    def frames():
        for i,c in enumerate(chunks):
            lo,hi=c['start'],c['end']
            plan=c.get('gar') or {}
            marks=sorted(plan.get('goals',[]),key=lambda v:v['slot'])
            phase=str(plan.get('phase','policy'))+'    k='+str(plan.get('budget',0))
            desc='   '.join(f"{g['role']} @{lo+g['slot']}" for g in marks if lo+g['slot']<=hi)
            desc='Targets     '+(desc or 'none')
            for t in [*range(lo,hi,STRIDE),hi]:
                samples.append([lo,t])
                yield panel(*rgb[i],seed,n,lo,t,phase,desc,[p[lo:t+1] for p in points])
        samples.extend([[n,n]]*FPS)
        final=panel(*rgb[-1],seed,n,n,n,'Terminal',f'{len(chunks)} model calls / {n} executed actions',
                    [p[-1:] for p in points],done=bool(result['native_success']))
        for _ in range(FPS):
            yield final
    encode(out/'review142.mp4',frames(),FPS)
    record=dict(seed=seed,steps=n,calls=len(chunks),native_success=bool(result['native_success']),
                video='review142.mp4',trace='executed142.npz',actual_rgb_steps=[c['start'] for c in chunks]+[n],
                camera='model_head and wrists at input; native final observation',
                terminal_wrists=rgb[-1][1] is not None,frames=len(samples),fps=FPS,
                frame_columns=['camera_step','measured_through_step'],frame_steps=samples,
                trace_stride=STRIDE,video_bytes=(out/'review142.mp4').stat().st_size,
                video_seconds=round(time.monotonic()-start,4))
    write_json(out/'review142.json',record)
    return record


if __name__=='__main__':
    import sys
    print(json.dumps(export(Path(sys.argv[1]))))
