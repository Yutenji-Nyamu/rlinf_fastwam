"""CPU-only export of experiment 185. Only small playback assets leave the server.
python collect.py --bank /path/to/gar183 --replay /path/to/review-replay-... --out /path/to/export
"""
import argparse,base64,hashlib,json,os,subprocess
from pathlib import Path
import numpy as np

read=lambda path:json.loads(path.read_bytes())
base=lambda path:base64.b64encode(path.read_bytes()).decode('ascii')
def cameras(bank,out):
    d=bank/'osRT185/5/seed-0'
    result=read(d/'result.json')
    assert result['n']==345 and result['seed']==0 and result['stable'] and result['at_end'] and result['success']
    with np.load(d/'rgb.npz') as z:
        rgb=z['rgb']
        assert rgb.shape==(346,3,240,320,3) and rgb.dtype==np.uint8 and np.array_equal(z['index'],np.arange(346))
    t=np.load(d/'control.npz')['diagnostic']
    assert t.shape==(346,48)
    with np.load(d/'reset.npz')as reset:
        assert np.array_equal(rgb[0],reset['rgb'])
    film=out/'ora.mp4'
    order=rgb.transpose(0,2,1,3,4).reshape(346,240,960,3)
    subprocess.run(['ffmpeg','-nostdin','-nostats','-v','error','-f','rawvideo','-pixel_format','rgb24',
        '-video_size','960x240','-framerate','20','-i','pipe:0','-an','-threads','2','-c:v','libx264',
        '-pix_fmt','yuv420p','-preset','fast','-crf','21','-movflags','+faststart','-y',film],input=order.tobytes(),check=True)
    info=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-of','json',film]))['streams'][0]
    assert info['codec_name']=='h264' and int(info['nb_frames'])==346 and int(info['width'])==960
    lift=1000*(t[:,42]-t[0,42])
    pull=1000*(t[0,44]-t[:,44])
    gap=np.linalg.norm(t[:,40:42]-t[:,43:45],axis=1)*1000
    markers=[0,int(np.argmax(pull>=100)),int(np.argmax(lift>=50)),int(np.argmax((gap<50)&(lift>7))),345]
    assert 0<min(markers[1:4]) and max(markers[1:4])<345
    print('OraSim',markers,round(max(lift),1),round(max(pull),1))
    return dict(video=base(film),marks=markers,tape=np.round(np.stack([pull,lift,gap,t[:,6]*100],axis=1).astype(float),2).tolist(),
                sec=result['policy_s'],wall=result['wall_s'],sha=hashlib.sha256(film.read_bytes()).hexdigest())

def episode(bank,replay,name):
    phys=replay/'physics'
    row=read(phys/(name+'.json'))
    start=row['start']
    obs=bank/'blind185a/inputs'/row['edits'][0]['key']
    z=np.load(obs/'visible.npz')
    k,e=z['intrinsic'][0],z['extrinsic'][0]
    def uv(x):
        w=x@e[:3,:3].T+e[:3,3]
        assert (w[:,2]>0).all()
        a=w@k.T
        return a[:,:2]/a[:,2:]
    assert np.max(abs(uv(z['xyz'][:,0])-z['uv'][:,0]))<1.1
    def track(n,v,goals):
        with np.load(phys/v['trace'])as t:
            x=t['states'][start:]
            w=t['world'][start:];obj=w[:,0];tray=w[:,1]
            lift=1e3*(obj[:,2]-t['world'][0,0,2])
            gap=1e3*np.linalg.norm(obj[:,:2]-tray[:,:2],axis=1)
            assert abs(gap[-1]-v['local']['drawer_xy_end_mm'])<.01
            assert len(x)==v['end']-start+1
            tape=np.column_stack([uv(obj),uv(x[:,26:29]),uv(x[:,33:36]),uv(tray),lift,gap,x[:,6]*100,x[:,13]*100])
            assert np.isfinite(tape).all()
            return dict(label=n,end=v['end'],passed=v['stable'],goals=goals,tape=tape.astype(float).round(2).tolist())
    variants=[track('GAR',row['baseline'],[])]
    for entry in sorted(row['edits'],key=lambda v:v['model'],reverse=True):
        assert entry['original_max_error']==0
        side=read(replay/entry['source']/(entry['model']+'-'+entry['key']+'.json'))
        goals=[]
        for g,f in zip(entry['goals'],side['request']['gar']['goals']):
            assert g['column']==f['offset'] and g['slot']==f['slot']
            goals.append(dict(slot=g['slot'],col=g['column'],before=g['baseline_mae'],after=g['edited_mae'],
                             request=f['values']))
        variants.append(track('PEAR' if entry['model']=='pear' else 'Fast-RUA',entry['edited'],goals))
    assert all(v['tape'][0]==variants[0]['tape'][0] for v in variants)
    print(name,[(v['label'],v['end'],v['passed'])for v in variants])
    return dict(seed=row['seed'],start=start,original=row['original_steps'],success=row['original_success'],
                images=[base(obs/(n+'.png'))for n in ('head','left_wrist','right_wrist','draft')],variants=variants)

def main():
    cli=argparse.ArgumentParser()
    for opt in ('bank','replay','out'):cli.add_argument('--'+opt,type=Path,required=True)
    a=cli.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    a.out.mkdir(exist_ok=True)
    cases=[episode(a.bank,a.replay,n)for n in ('1997-160','1097-160','871-160','871-0')]
    content=dict(cases=cases,ora=cameras(a.bank,a.out))
    b=json.dumps(content,separators=(',',':'),allow_nan=False).encode()
    file=a.out/'gallery.json';file.write_bytes(b)
    print(file,len(b),hashlib.sha256(b).hexdigest())

if __name__=='__main__':main()
