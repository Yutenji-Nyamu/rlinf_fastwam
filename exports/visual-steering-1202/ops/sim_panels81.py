"""Dojo head-camera acceptance data. Use same-state policy counterfactuals, not asynchronous trajectories."""
from pathlib import Path
import sys,json
import numpy as np
from sim_ipc80 import small
from sim_replay81 import delta,read
from PIL import Image

RUNS=('live65/1','live65/2','recheck65/1','recheck65/2')
SHOW=(('live65/1',50,4),('live65/1',250,6),('recheck65/1',300,5),('recheck65/2',300,6),
      ('live65/2',550,5),('live65/2',150,7),('recheck65/1',50,5),('recheck65/1',500,7))


def report(d):
    s=d.parents[1]
    d.mkdir()
    result=[]
    for key in RUNS:
        p=s/'accel65'/key/'case/worker'
        ids=read(p/'reset-audit.json')['layout_ids']
        ends=read(p/'progress.json')['counts']
        for t in range(50,700,50):
            if not (p/f'anchor{t}.npy').exists():continue
            native=np.load(p/f'anchor{t}.npy')
            candidate=np.load(p/f'act{t}.npy')
            np.testing.assert_array_equal(native[:4],candidate[:4])
            rms,grip=delta(candidate,native)
            with np.load(p/f'input{t}.npz')as f:
                frames=f['main'][4:]
                wrists=f['wrists'][4:]
                state=f['state'][4:]
            mixed=np.load(p/f'candidate{t}.npy')
            head,synthetic=small(frames),small(mixed)
            for i in range(4,8):
                if t>=int(ends[i]):continue
                j=i-4
                a,b=native[i],candidate[i]
                da=np.degrees(a-b)
                dc=abs(da[:,[0,1,2,3,4,5,7,8,9,10,11,12]])
                h,g=head[j],synthetic[j]
                err=abs(h.astype('f')-g)
                detail=dict(source=key,layout=int(ids[i]),row=i,step=t,rms=float(rms[i]),grip_max=float(grip[i]),
                       l_rms=float(np.sqrt((da[:,:6]**2).mean())),r_rms=float(np.sqrt((da[:,7:13]**2).mean())),
                       peak_by_action=[round(float(v),3)for v in dc.max(1)],
                       image_mae=float(err.mean()),p95=float(np.percentile(err,95)),
                       same_pixels=float(np.all(h==g,axis=2).mean()))
                result.append(detail)
                if (key,t,i)in SHOW:
                    num=SHOW.index((key,t,i))
                    wh=small(wrists[j])
                    reduced=np.asarray(Image.fromarray(frames[j]).resize((320,240),Image.Resampling.BOX))
                    smallhead=small(reduced[None])[0]
                    diff=np.abs(g.astype('f')-h).mean(2)
                    dx=np.minimum(np.rint(diff*4),255).astype(np.uint8)
                    m=np.concatenate([h,g,smallhead,*wh,np.repeat(dx[...,None],3,axis=2)],axis=1)
                    assert m.shape==(224,1344,3)
                    Image.fromarray(m).save(d/f'strip-{num}.png')
                    detail.update(panel=num,
                        gripper1=np.stack([a[:,6],b[:,6]],0).round(5).tolist(),
                        gripper2=np.stack([a[:,13],b[:,13]],0).round(5).tolist(),
                        grip_state=state[j][[6,13]].tolist())
    (d/'panel.json').write_text(json.dumps(dict(rows=result)))
    print(len(result),len(list(d.glob('*.png'))),flush=True)


if __name__=='__main__':report(Path(sys.argv[1]))
