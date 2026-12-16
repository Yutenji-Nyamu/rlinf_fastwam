"""Test the imported diffuse term using the actual material partition and depth coverage."""
import numpy as np, cv2, json, sys
from pathlib import Path
from PIL import Image
from xml.etree import ElementTree as ET
from sim_atlas66 import zbuf

def main(root,meshes):
    prev=root.parent/'accel67'
    m=json.loads((root/'materials/stats.json').read_bytes())
    p=root.parent/'accel66/light'
    geom=dict(np.load(p/'geo.npz'))
    frames=np.load(prev/'library/compact.npz')
    actual=json.loads((p/'capture.json').read_bytes())
    assert actual['links'][:52]==m['names'][:52]
    report=[]
    fills={}
    for number,part in enumerate(m['parts']):
        link=part['part'].split('_',1)[-1]
        if not part['textured'] or part['link']>=52 or not link.startswith('link') or max(part['range_uv'])>0:continue
        xml=ET.parse(meshes/(link+'.dae'))
        pictures=xml.findall('.//{*}library_images//{*}init_from')
        if len(pictures)!=1:continue
        tex=meshes/Path(pictures[0].text).name
        pixels=np.asarray(Image.open(tex).convert('RGB'))
        if pixels.shape[:2]!=(int(part['texture']['height']),int(part['texture']['width'])):continue
        assert np.equal(pixels,pixels[0,0]).all()
        fills[number]=pixels[0,0]
    # Reconstruct the original triangle to material mapping before any simplification.
    groups=[]
    for i in range(len(actual['links'])):
        f=geom[f'f{i}'].astype('i')
        if i>=52:groups.append([(f,-2)]);continue
        ids=[j for j,k in enumerate(m['parts']) if k['link']==i]
        bounds=np.cumsum([m['parts'][j]['verts'] for j in ids])
        assert bounds[-1]==len(geom[f'v{i}'])
        lookup=np.searchsorted(bounds,f,side='right')
        assert (lookup==lookup[:,0:1]).all()
        groups.append([(f[lookup[:,0]==j],k) for j,k in enumerate(ids)])
    rgb_stack=frames["head_raw"].copy()
    for ix,t in enumerate(range(50,251,50),1):
        data=np.load(p/f'f{t}.npz')
        real=data['rgb'][0]
        cast=frames['head_raw'][ix].copy()
        old=frames['head_warp'][ix].copy()
        raw=frames['head_native'][ix]
        assert np.array_equal(real,raw)
        eye=data['eye'][0];M=data['poses']
        depth=np.load(p/'f0.npz')['empty_z'][0].copy()
        depth[depth<=.01]=999.
        h,w=depth.shape
        tag=np.full((h,w),-1,'i')
        focal=data['K'][0,0,0]
        for i,group in enumerate(groups):
            T=np.linalg.inv(eye)@M[i]
            v=geom[f'v{i}']@T[:3,:3].T+T[:3,3]
            v[:,2]*=-1
            v[:,:2]=v[:,:2]*np.array([focal,-focal])/np.maximum(v[:,2:],1e-7)+[w/2-.5,h/2-.5]
            for tri,j in group:zbuf(v,tri,depth,tag,j)
        affected=np.isin(tag,list(fills))
        # Isolate the fallback where the old reprojection was unchanged and the surface has constant color.
        fallback=affected&np.all(cast==old,axis=2)
        fixed=cast.copy()
        for num,rgb in fills.items():fixed[fallback&(tag==num)]=rgb
        rgb_stack[ix]=fixed
        def metrics(mask):
            return dict(count=int(mask.sum()),**({key:float(abs(a[mask].astype('f')-real[mask]).mean())for key,a in [('old',old),('library',cast),('fixed',fixed)]} if mask.any() else {}))
        report.append(dict(tick=t,all=metrics(tag>=0),affected=metrics(affected),fallback=metrics(fallback)))
        if t in (150,250):
            comparison=np.hstack([real,cast,fixed])
            cv2.imwrite(str(root/f'color-{t}.png'),comparison[:,:,::-1])
    dest=root/'test'
    dest.mkdir(exist_ok=True)
    # Reuse unchanged policy evaluator for the held-out observations.
    f={k:frames[k]for k in frames.files if k.split('_')[-1] in ('raw','native','warp','service')}
    for side in ('left','right'):f[side+'_paint']=f[side+'_raw'].copy()
    f['head_paint']=rgb_stack
    np.savez(dest/'compact.npz',**f)
    (dest/'capture.json').write_bytes((prev/'library/capture.json').read_bytes())
    obj=dict(parts=len(fills),rgb={str(j):rgb.tolist()for j,rgb in fills.items()},frames=report)
    (root/'color.json').write_text(json.dumps(obj))
    print(len(fills),report[0],report[-1])
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
