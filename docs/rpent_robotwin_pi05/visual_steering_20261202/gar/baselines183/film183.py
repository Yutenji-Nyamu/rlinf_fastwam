"""Encode recorded simulation cameras side by side. Does not synthesize intermediate frames."""
import sys,subprocess,hashlib,json
from pathlib import Path
from evidence import audit,sha
import numpy as np

def landmarks(directory,passed):
    # From recorded telemetry only. Never part of an agent's input.
    with np.load(directory/'control.npz') as x:t=x['diagnostic']
    checks={'pull10':t[0,44]-t[:,44]>=.10,'lift5':t[:,42]-t[0,42]>=.05,
            'align':(np.abs(t[:,40:42]-t[:,43:45]).max(1)<.05)&(t[:,42]>t[0,42]+.007)}
    out={'start':0}
    for key,good in checks.items():
        steps=np.flatnonzero(good)
        if len(steps):out[key]=int(steps[0])
    if passed:out['pass']=int(len(t)-1)
    else:
        assert len(t)==401
        out.update(q1=100,mid=200,q3=300,stop=400)
    return dict(sorted(out.items(),key=lambda z:z[1]))

def film(bank,directory,output,failure=False):
    result=audit(directory,bank)
    if failure:
        assert result['model']=='ora' and not result['tuned'] and result['steps']==400
        assert not any((result['official'],result['after_200']['success'],result['at_end']['success']))
    elif not(result['official']and result['after_200']['success']and result['at_end']['success']):
        raise ValueError('not a confirmed success')
    images=np.load(directory/'rgb.npz')
    rgb=images['rgb']
    frames,_,h,w,_=rgb.shape
    assert frames>1 and rgb.dtype==np.uint8
    order=images['index'] if 'index' in images.files else np.arange(frames)
    assert order[0]==0 and np.all(np.diff(order)>0)
    fps=20 if result['continuous'] else max(1,round(frames/12))
    path=Path(output)
    path.parent.mkdir(parents=True,exist_ok=True)
    raw=rgb.transpose(0,2,1,3,4).reshape(frames,h,3*w,3)
    cmd=['ffmpeg','-nostdin','-nostats','-v','error','-f','rawvideo','-pixel_format','rgb24',
      '-video_size',f'{3*w}x{h}','-framerate',str(fps),'-i','pipe:0','-an','-threads','2','-c:v','libx264',
      '-pix_fmt','yuv420p','-preset','fast','-crf','24','-movflags','+faststart','-y',str(path)]
    subprocess.run(cmd,input=raw.tobytes(),check=True)
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-of','json',path]))['streams'][0]
    assert probe['codec_name']=='h264'and int(probe['nb_frames'])==frames and int(probe['width'])==3*w
    result.update(chapters=landmarks(directory,not failure),fps=fps,video=path.name,size=path.stat().st_size,video_sha256=sha(path),steps_shown=order.tolist())
    path.with_suffix('.json').write_text(json.dumps(result,ensure_ascii=False))
    print(json.dumps({k:v for k,v in result.items()if k not in ['steps_shown']}))
if __name__=='__main__':
    assert sys.argv[4:] in ([],["--failure"])
    film(json.loads(Path(sys.argv[1]).read_bytes()),Path(sys.argv[2]),Path(sys.argv[3]),failure=bool(sys.argv[4:]))
