"""All-layout visibility and material audit for Dojo's fixed camera on archived SpatialRT images.
The renderer takes geometry, transforms and the original synthetic frame only. No native image,
policy decision, success label or current ray hit from Isaac Sim is available to the renderer.
"""
import ast,sys,json,time
from pathlib import Path
from functools import lru_cache
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import open3d as o3
from sim_cpu79 import save


def read(p):
    return json.loads(p.read_bytes())


def data_for_layout(spec,g,assets):
    result={}
    for index,key in enumerate(spec['links']):
        if '/bottle/'not in key:continue
        asset=int(key.rsplit('/',1)[1].split('_')[1])
        item=assets[str(asset)]
        base=texture_root/item['folder']
        t=[cv2.imread(str(base/k))[:,:,::-1].copy() for k in item['files']]
        changes=[]
        for shader in item['prims']:
            if shader['name'].split('/')[-1] not in ('baseColorTex','tex_base_color','Image_Texture'):continue
            properties=shader['inputs']
            scale=ast.literal_eval(properties.get('inputs:scale','(1,1)'))
            if len(scale)==4:  # UsdUVTexture RGBA multiplier, not a UV transform.
                assert tuple(scale)==(1,1,1,1)
                scale=(1.,1.)
            offset=ast.literal_eval(properties.get('inputs:offset','(0,0)'))
            assert float(properties.get('inputs:rotation',0))==0.
            changes.append((np.asarray(scale),np.asarray(offset)))
        assert len(t)==len(changes)
        with np.load(base/f"uv{item['index']}.npz") as z:
            idx,uv,layer=(z[k]for k in ('index','uv','layer'))
        tri=g[f'f{index}']
        if len(tri)*3==len(idx):
            corners=np.arange(len(idx)).reshape(-1,3)
        else:
            assert len(tri)*2==len(idx)
            quads=np.arange(len(idx)).reshape(-1,4)
            corners=np.concatenate([quads[:,[0,1,2]],quads[:,[0,2,3]]])
        assert np.array_equal(idx[corners],tri)
        assert (layer[corners]==layer[corners[:,:1]]).all()
        if (layer<0).any():
            assert asset in (50,60)
            assert all(p['inputs'].get('inputs:base_color_factor','(1, 1, 1)')=='(1, 1, 1)' for p in item['prims'])
        result[index]=(asset,t,uv[corners],layer[corners[:,0]],changes)
    assert sorted(result)==[1,2,3,4]
    return result


def scene_for(g):
    scene=o3.t.geometry.RaycastingScene(nthreads=1)
    scene.add_triangles(np.ascontiguousarray(g[0],dtype='f'),np.ascontiguousarray(g[1],dtype=np.uint32))
    return scene


class Surface:
    """Use the same mesh-local acceleration structure as each body moves."""
    def __init__(self,d,assets):
        self.info=read(d/'links.json')
        with np.load(d/'meshes.npz') as f:
            g=dict(f)
        self.atlas=data_for_layout(self.info,g,assets)
        self.trace=[]
        self.bounds=[]
        for j,_ in enumerate(self.info['links']):
            v,tri=g[f'v{j}'],g[f'f{j}']
            self.trace.append(scene_for((v,tri)))
            self.bounds.append(np.stack(np.meshgrid(*zip(v.min(0),v.max(0)))).reshape(3,-1).T)
        self.bounds=np.array(self.bounds)
        board=np.zeros((480,640),np.uint8)
        cv2.fillConvexPoly(board,np.array([[194,82],[470,82],[639,417],[57,417]],np.int32),1)
        self.board=board

    def query(self,cam,poses,spp):
        f=288.13254
        view=Rotation.from_quat(cam[[4,5,6,3]]).as_matrix()
        r=Rotation.from_quat(poses[:,3:]).as_matrix()
        centers=poses[:,:3]-cam[:3]
        boxes=(self.bounds@r.transpose(0,2,1)+centers[:,None,:])@view
        corners=(boxes[:,:,:2]/np.maximum(-boxes[:,:,2:],1.e-7))*[f,-f]+[320,240]
        mn=corners.min(1)-1
        mx=corners.max(1)+1
        visible=(boxes[:,:,2].min(1)<0)
        occupied=np.zeros((480,640),np.bool_)
        for j in self.atlas:
            if not visible[j]:continue
            x0,y0=np.maximum(np.floor(mn[j]).astype(int),[0,0])
            x1,y1=np.minimum(np.ceil(mx[j]).astype(int),[640,480])
            if x1>x0 and y1>y0:occupied[y0:y1,x0:x1]=True
        yi,xi=np.nonzero(occupied)
        if len(xi)==0:return xi,yi,np.zeros((0,3)),np.zeros(0),{}
        off=(np.arange(spp)+.5)/spp
        x=(xi[:,None]+np.tile(off,spp)).ravel()
        y=(yi[:,None]+np.repeat(off,spp)).ravel()
        rays=np.stack([(x-320)/f,(240-y)/f,-np.ones_like(x)],1)@view.T
        board=self.board[y.astype(int),x.astype(int)]>0
        depth=np.where(board&(rays[:,2]<0),(.765-cam[2])/np.minimum(-1.e-8,rays[:,2]),100.).astype('f')
        label=np.full(len(depth),-1,int)
        face=np.zeros(len(depth),int)
        bary=np.zeros((len(depth),2),'f')
        # trace only rays inside the projected bounds of a bottle; test other bodies for occlusion.
        for j,scene in enumerate(self.trace):
            if not visible[j]:continue
            sel=np.flatnonzero((x>=mn[j,0])&(x<=mx[j,0])&(y>=mn[j,1])&(y<=mx[j,1]))
            if not len(sel):continue
            o=(-centers[j])@r[j]
            packet=np.concatenate([np.broadcast_to(o,(len(sel),3)),rays[sel]@r[j]],1).astype('f')
            hit=scene.cast_rays(o3.core.Tensor(packet),nthreads=1)
            t=hit['t_hit'].numpy()
            keep=t<depth[sel]
            idx=sel[keep]
            depth[idx]=t[keep]
            label[idx]=j
            face[idx]=hit['primitive_ids'].numpy()[keep]
            bary[idx]=hit['primitive_uvs'].numpy()[keep]
        rgb=np.zeros((len(depth),3),np.float32)
        valid=(label>=1)&(label<=4)
        counts={}
        for j,(asset,tex,corners,layer,transforms) in self.atlas.items():
            select=np.flatnonzero(label==j)
            if not len(select):continue
            tr=face[select];bc=bary[select]
            uv=np.sum(corners[tr]*np.c_[1.-bc.sum(1),bc][:,:,None],axis=1)
            st=uv*np.array([1.,-1.])+[0.,1.]
            rgb[select]=255.
            counts[asset]=[len(select),int((layer[tr]<0).sum())]
            for slot,im in enumerate(tex):
                m=layer[tr]==slot
                if not m.any():continue
                s,b=transforms[slot]
                uv0=(st[m]*s+b)*[im.shape[1],im.shape[0]]-.5
                v=im
                # OpenCV's maximum remap dimension is 32767.
                mapped=np.concatenate([cv2.remap(v,p[:,None,:].astype('f'),None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)[:,0]
                                       for p in np.array_split(uv0,1+len(uv0)//24000)])
                rgb[select[m]]=mapped
        return xi,yi,rgb.reshape(len(xi),-1,3).mean(1),valid.reshape(len(xi),-1).mean(1),counts

    def render(self,cam,pose,synthetic,spp):
        xi,yi,fg,alpha,counts=self.query(cam,pose,spp)
        result=synthetic.copy()
        result[yi,xi]=np.clip(fg+(1.-alpha[:,None])*synthetic[yi,xi],0,255).round().astype('uint8')
        visible=np.zeros(alpha.shape,bool) if not len(alpha) else alpha>.999
        return result,(yi[visible],xi[visible]),counts


def run(d,n,spp):
    global texture_root
    d.mkdir()
    cv2.setNumThreads(1)
    s=d.parents[1]
    texture_root=d.parent/'assets83'
    assets=read(texture_root/'materials.json')
    results=[]
    # Timing includes object visibility, texel evaluation and image merge.
    for rank in (1,2):
        for i in range(4,8):
            anchor=s/f'accel65/live65/{rank}/case/worker'
            item=Surface(anchor/f'layout{i}',assets)
            for repeat in ('live65','recheck65'):
                batch=s/f'accel65/{repeat}/{rank}/case/worker'
                assert read(batch/f'layout{i}/links.json')['links']==item.info['links']
                start=read(batch/'progress.json')['counts'][i]
                for t in range(50,min(700,start),50):
                    with np.load(batch/f'input{t}.npz')as f:
                        view=f['view'][i-4]
                        pose=f[f'physics{i}']
                        ref=f['main'][i]
                    rgb=np.load(batch/f'candidate{t}.npy')[i-4]
                    tick=time.perf_counter()
                    changed,select,count=item.render(view,pose,rgb,spp)
                    dt=time.perf_counter()-tick
                    errors=[]
                    for image in (rgb,changed):
                        pixels=abs(image[select].astype('f')-ref[select])
                        errors.append(float(pixels.sum()/max(1,pixels.size)))
                    mask=np.any(changed!=rgb,axis=-1)
                    code=f'{repeat}-{rank}-{i}-{t}'
                    # Store sparse RGB replacements only. These are local replay artifacts.
                    np.savez_compressed(d/f'{code}.npz',index=np.flatnonzero(mask),color=changed[mask])
                    row=dict(key=code,layout=(rank-1)*4+i-4,step=t,counts=count,n=len(select[0]),ms=1000*dt,mae=errors)
                    results.append(row)
                    if (t,i,rank)in [(250,6,1),(300,5,1),(300,6,2),(550,5,2),(150,7,2),(500,7,1)]:
                        from PIL import Image
                        Image.fromarray(np.concatenate([ref, rgb,changed],axis=1)).save(d/f'{code}.png')
                    if len(results)>=n:break
                save(d/'surface.json',results)
                print(len(results),repeat,rank,i,round(dt*1000,1),flush=True)
                if len(results)>=n:return
            del item


if __name__=='__main__':
    run(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))
