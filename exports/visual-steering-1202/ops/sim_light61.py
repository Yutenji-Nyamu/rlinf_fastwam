
from pathlib import Path
import io,zipfile,json
from PIL import Image
import numpy as np
from scipy.ndimage import gaussian_filter
def watch(root):
    old=root.parent/'accel60'
    jobs=[('dojo',old/'shadow/DE/spatial/worker/spatial-lod.npz'),('cabinet',old/'colour/compact.npz')]
    stats={}
    with zipfile.ZipFile(root/'lighting.zip','w') as gallery:
        for task,input_file in jobs:
            frames=np.load(input_file)
            results={}
            data={}
            for camera in ['head','left','right']:
                key=camera+'_'
                tag=('tint' if camera=='head' else 'leftdetail') if task=='dojo' else 'warp'
                pred=frames[key+tag].astype('f')
                gt=frames[key+'native'].astype('f')
                # Fit only frame 50, do not use test pixels for the transfer function.
                def fit(mask):
                    a=pred[1][mask]; b=gt[1][mask]
                    gain=np.clip((a*b).sum(0)/((a*a).sum(0)+1.e-6),.8,1.2)
                    return gain
                gain=fit(np.ones(gt.shape[1:3],bool))
                exposure=(pred*gain).clip(0,255)
                # Using the native point-spread function also affects edge fidelity.
                soft=gaussian_filter(pred,(0,.72,.72,0))
                luminance=pred.mean(-1)
                region=np.stack([luminance<65,(luminance>=65)&(luminance<180),luminance>=180])
                split=np.zeros_like(pred)
                for bins in region:
                    weight=gaussian_filter(bins.astype('f'),(0,1,1))
                    split+=weight[...,None]*pred*fit(bins[1])
                choices=dict(native=gt,base=pred,gain=exposure,blur=soft,zones=split)
                record={}
                for name,a in choices.items():
                    pic=a.clip(0,255).round().astype('uint8')
                    diff=abs(pic[2:]-gt[2:])
                    record[name]=dict(mae=float(diff.mean()),p95=float(np.percentile(diff,95)),edges=float((diff.max(-1)>30).mean()))
                    for t in (2,3,4):
                        b=io.BytesIO()
                        Image.fromarray(pic[t]).save(b,format='JPEG',quality=95)
                        gallery.writestr(f'{task}/{camera}/{name}/{t*50}.jpg',b.getvalue())
                    data[key+dict(native='native',base='raw',gain='paint',blur='warp',zones='clean')[name]]=pic
                results[camera]=dict(gain=gain.tolist(),metrics=record)
            dest=root/'lighting'/task
            dest.mkdir(exist_ok=True,parents=True)
            if task=='cabinet':
                (dest/'capture.json').write_bytes((old/'rt/capture.json').read_bytes())
                np.savez(dest/'compact.npz',**data)
            else:
                (dest/'spatial/worker').mkdir(parents=True,exist_ok=True)
                for f in ['measurement.json','observations.npz']:
                    path=dest/'spatial/worker'/f
                    if not path.exists():path.symlink_to((root.parent/'profile58/DE/spatial/worker'/f).resolve())
                np.savez(dest/'spatial/worker/spatial-lod.npz',**data)
            stats[task]=results
    (root/'lighting/stats.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':
    import sys
    watch(Path(sys.argv[1]))
