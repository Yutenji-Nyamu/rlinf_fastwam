"""Reproject robot pixels from an independent demonstration. No target color in the atlas."""
import os,sys,json
from pathlib import Path
import cv2,numpy as np
from sim_atlas66 import zbuf

def transfer(folder):
    root=folder.parent/'accel66/light'
    dest=folder/'library'
    dest.mkdir(exist_ok=True)
    bank=folder/'calib'
    tick=[0,50,100,150,200,250]
    calibration=(bank/'capture.json').is_file()
    if not calibration:bank=root
    lib=[dict(np.load(bank/f'f{i}.npz'))for i in (tick if calibration else tick[:3])]
    (dest/'source.json').write_text(json.dumps(dict(cross=calibration,ticks=tick if calibration else tick[:3])))
    assets=json.loads((bank/'capture.json').read_bytes())
    (dest/'capture.json').write_bytes((root/'capture.json').read_bytes())
    frames=dict(np.load(root/'compact.npz'))
    for side in ('head','left','right'):
        for key in ('raw','paint','clean'):
            frames[side+'_'+key]=frames[side+'_warp'].copy()
    cap=json.loads((root/'capture.json').read_bytes())
    names=cap['links']
    ids=[i for i,k in enumerate(names) if not k.startswith('link_') and 'mouse' not in k]
    g=dict(np.load(root/'geo.npz'))
    data=[dict(np.load(root/f'f{i}.npz'))for i in (0,50,100,150,200,250)]
    out=[]
    warp=np.load(root/'compact.npz')['head_warp']
    assert all(names[i]==assets['links'][i] for i in ids)
    for ix in range(1,6):
        q=data[ix]
        M=q['poses']
        cam=q['eye'][0]
        focus=q['K'][0,0,0]
        d=data[0]['empty_z'][0].copy()
        d[d<=.01]=999.
        tag=np.full(d.shape,-1,'i')
        h,w=d.shape
        for k,name in enumerate(names):
            T=np.linalg.inv(cam)@M[k]
            v=g[f'v{k}']@T[:3,:3].T+T[:3,3]
            v[:,2]*=-1
            v[:,:2]=v[:,:2]*np.array([focus,-focus])/np.maximum(v[:,2:],1e-7)+[w/2-.5,h/2-.5]
            zbuf(v,g[f'f{k}'].astype('i'),d,tag,k)
        arm=np.isin(tag,ids)
        yy,xx=np.where(arm)
        link=tag[yy,xx]
        P=np.stack([(xx+.5-w/2)/focus,(h/2-yy-.5)/focus,-np.ones(len(xx))],1)*d[yy,xx,None]
        T=(np.linalg.inv(M)@cam)[link]
        local=(T[:,:3,:3]@P[...,None])[...,0]+T[:,:3,3]
        covered=np.zeros(len(xx),bool)
        new=warp[ix].copy()
        def measure():
            return float(np.abs(new[arm].astype('f')-q['rgb'][0][arm]).mean())
        rec={'step':ix*50,'pixels':int(arm.sum()),'mae':measure(),'source':[]}
        best=np.full(len(xx),1.e3)
        seen=new.copy()
        def candidates(src):
            for eye in range(3):
                tr=np.linalg.inv(src['eye'][eye])@src['poses'][link]
                pos=(tr[:,:3,:3]@local[...,None])[...,0]+tr[:,:3,3]
                z=-pos[:,2]
                x,y=np.floor(pos[:,:2]*np.array([1,-1])*src['K'][eye,0,0]/np.maximum(z[:,None],.001)+[w/2,h/2]).astype('i').T
                ok=(x>=0)&(x<w)&(y>=0)&(y<h)&(z>.01)
                x=np.clip(x,0,w-1);y=np.clip(y,0,h-1)
                ok&=abs(src['z'][eye][y,x]-z)<.005
                err=abs(src['z'][eye][y,x]-z)
                yield ok,err,src['rgb'][eye][y,x]
        for src in (lib if calibration else lib[:ix]):
            for ok,err,color in candidates(src):
                pick=ok&(~covered)
                new[yy[pick],xx[pick]]=color[pick]
                covered|=ok
                pick=ok&(err<best)
                seen[yy[pick],xx[pick]]=color[pick]
                best[pick]=err[pick]
            rec['source'].append([float(covered.mean()),measure()])
        frames['head_raw'][ix]=new
        frames['head_paint'][ix]=seen
        rec['nearest']=float(np.abs(seen[arm].astype('f')-q['rgb'][0][arm]).mean())
        for src in data[:1]:
            for ok,err,color in candidates(src):
                pick=ok&(err<best)
                seen[yy[pick],xx[pick]]=color[pick]
                best[pick]=err[pick]
        frames['head_clean'][ix]=seen
        rec['plus_reset']=float(np.abs(seen[arm].astype('f')-q['rgb'][0][arm]).mean())
        for key in ['native','warp','raw','paint','clean']:
            cv2.imwrite(str(dest/f'{key}{ix}.png'),frames['head_'+key][ix,:,:,::-1])
        out.append(rec)
    (dest/'atlas.json').write_text(json.dumps(out))
    np.savez(dest/'compact.npz',**frames)
    print('atlas complete',flush=True)
    return dest
if __name__=='__main__':
    from sim_twin_rt import predict
    predict(transfer(Path(sys.argv[1])))
