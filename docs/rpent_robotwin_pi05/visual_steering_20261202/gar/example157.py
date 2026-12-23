"""Export unmodified recorded observation frames and command data for two local teaching examples."""
from switch155 import M,write,read
import base64,io,json
import numpy as np
from PIL import Image
def png(x):
    io0=io.BytesIO()
    Image.fromarray(x).save(io0,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(io0.getvalue()).decode()
def show():
    source=M/'frames155'
    r=next(r for r in read(source/'manifest.json')if r['style']=='fast'and r['seed']==0)
    with np.load(source/(r['key']+'.npz'))as f:
        rgb=f['rgb']
        assert len(rgb)==len(r['starts'])==40
        fast=dict(starts=r['starts'],length=r['stop'],images=[png(img[0])for img in rgb])
    R=M/'views157'
    item=next(r for r in read(R/'ends.json') if r['key']=='281-carry')
    all_images=np.load(M/'frames152'/(item['source']+'-rgb.npy'),mmap_mode='r')
    clocks=[v['start']for v in item['views']]
    images=[png(all_images[v['frame'],0])for v in item['views']]
    target=1+item['views'][0]['mask'][0]+clocks[0]
    with np.load(R/'281-carry.npz') as f:
        a=f['0.0'];b=f['1.0']
        dim=int(np.argmax(np.abs(a[target,:6]-b[target,:6])))
        follow=dict(starts=clocks,images=images,left=np.rad2deg(a[:,dim]).round(3).tolist(),
            right=np.rad2deg(b[:,dim]).round(3).tolist(),target=target,joint=dim+1)
    mid=np.load(M/'interval157/281-carry-0.5.npy')
    assert read(M/'interval157/281-carry-0.5.json')['settled']
    follow['mid']=np.rad2deg(mid[:,dim]).round(3).tolist()
    print(follow['mid'][target])
    print(fast['length'],clocks,target,dim+1,follow['left'][target],follow['right'][target],flush=True)
    write(M/'example157.json',dict(fast=fast,follow=follow))
if __name__=='__main__':show()
