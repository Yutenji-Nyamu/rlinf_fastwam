"""Geometry-only, three-view RoboTwin camera. Source colour is available only at reset.

The second texture source is seed 0 from a separate run. Only the 56 robot and
cabinet links with identical vertices and topology are shared. GEOMETRY and
poses drive visibility; separate controls hold lighting or shadowing constant.
"""
from pathlib import Path
import json,hashlib,sys,time
import numpy as np
from numba import njit
from scipy.spatial.transform import Rotation
import cv2

from sim_loop86 import SEEDS,reference
from sim_cpu79 import save
from sim_live79 import ROOT

S=ROOT.parent
PIN='SpatialRT-3efb6ca85f67396130b714274e786a7a793dde11'
sys.path[:0]=[str(S/PIN),str(S/'accel72/src')]
from sim_atlas66 import zbuf
import sim_cabinet78
from spatialrt.adapters.robolab import _decimate_single_group
from spatialrt.ops.splitspace import DynamicMeshRegistry,SplitSpaceSensor,GBufferSplitSpaceSensor,MAX_TILE_TRIS
cv2.setNumThreads(1)


def read(p):
    return json.loads(p.read_bytes())


def mats(p):
    t=np.zeros((len(p),4,4),'f')
    t[:,:3,:3]=Rotation.from_quat(p[:,[4,5,6,3]]).as_matrix()
    t[:,:3,3]=p[:,:3]
    t[:,3,3]=1
    return t


def packet(c):
    with np.load(c)as src:
        return np.concatenate((src['model_head'][None],src['wrists']))


@njit(nogil=True)
def plate(eye,inv_head,f,image,out,d):
    # SAPIEN pinhole optics: rigid table and wall in the same world as the scene.
    h,w=out.shape[:2]
    a,b,c=eye[:3,3]
    for y in range(h):
        for x in range(w):
            u,v=(x+.5-w/2)/f,(h/2-y-.5)/f
            i=eye[0,0]*u+eye[0,1]*v-eye[0,2]
            j=eye[1,0]*u+eye[1,1]*v-eye[1,2]
            k=eye[2,0]*u+eye[2,1]*v-eye[2,2]
            table=(.74-c)/k if k<-.00001 else 100.
            wall=(.40-b)/j if j>.00001 else 100.
            if wall<table or table<.001:
                d[y,x]=wall if wall>.01 else 100.
                out[y,x,0],out[y,x,1],out[y,x,2]=232,217,217
                continue
            d[y,x]=table
            X,Y,Z=a+table*i,b+table*j,.74
            m=inv_head
            z=-(m[2,0]*X+m[2,1]*Y+m[2,2]*Z+m[2,3])
            p=(m[0,0]*X+m[0,1]*Y+m[0,2]*Z+m[0,3])*f/max(.01,z)+w/2
            q=-(m[1,0]*X+m[1,1]*Y+m[1,2]*Z+m[1,3])*f/max(.01,z)+h/2
            for n in range(3):out[y,x,n]=image[min(h-1,max(0,int(q))),min(w-1,max(0,int(p))),n]


@njit(nogil=True)
def paint(out,depth,labels,rel,colors,ranges,init_rgb,init_z,fallback,f):
    h,w=depth.shape
    seen=0
    total=0
    for y in range(h):
        for x in range(w):
            idx=labels[y,x]
            if idx<0:continue
            total+=1
            d=depth[y,x]
            X,Y,Z=(x+.5-w/2)/f*d,(h/2-y-.5)/f*d,-d
            source=-1
            for n in range(3 if idx==56 else len(rel)):
                m=rel[n,idx]
                z=-(m[2,0]*X+m[2,1]*Y+m[2,2]*Z+m[2,3])
                if z<.01:continue
                u=int(np.floor((m[0,0]*X+m[0,1]*Y+m[0,2]*Z+m[0,3])*f/z+w/2))
                v=int(np.floor(-(m[1,0]*X+m[1,1]*Y+m[1,2]*Z+m[1,3])*f/z+h/2))
                if not(0<=u<w and 0<=v<h):continue
                native=init_z[n,v,u] if n<3 else ranges[n-3,v,u]
                if abs(native-z)<.005:
                    source=n
                    seen+=1
                    break
            for k in range(3):
                if source<0:out[y,x,k]=fallback[idx,k]
                elif source<3:out[y,x,k]=init_rgb[source,v,u,k]
                else:out[y,x,k]=colors[source-3,v,u,k]
    return seen,total


def coordinates(eyes,links):
    return np.linalg.inv(eyes)[:,None]@links


class Camera:
    def __init__(self,use_cuda):
        start=time.perf_counter()
        src=S/'accel75/detached'
        sim_cabinet78.root=S
        data=read(src/'capture.json')
        spec=read(ROOT/'survey79/53/events.json')
        self.digest=spec['digest']
        names=[e['name']for e in spec['events']if e['kind']=='entity']
        self.order=[names.index(t.rsplit('-',1)[0])for t in data['links']]
        assert sorted(self.order)==list(range(3,60))
        self.geo=[]
        reg=DynamicMeshRegistry()
        bank=S/'accel67/calib'
        assert read(bank/'capture.json')['seed']==0 and 0 not in SEEDS
        with np.load(src/'geo.npz')as g, np.load(bank/'geo.npz')as other:
            for j,t in enumerate(data['links']):
                v,f,c=(g[f'{k}{j}']for k in 'vfc')
                if j<56:assert np.array_equal(v,other[f'v{j}'])and np.array_equal(f,other[f'f{j}'])
                if len(f)>1700:
                    v,f,c,_,_=_decimate_single_group(v,f,c,np.full(len(v),.4,dtype='f'),None,1700)
                self.geo.append((v.astype('f'),f.astype('i')))
                reg.add_link_mesh(v,f,name=t,vertex_colors_rgb=c)
        with np.load(src/'fixed-plate.npz')as p:self.blank=p['rgb'];self.z=p['z'].astype('f')
        with np.load(src/'f0.npz')as p:
            self.f=float(p['K'][0,0,0])
            self.head=p['eye'][0].astype('f')
        self.inv=np.linalg.inv(self.head)
        self.width=self.z.shape[1]
        self.height=self.z.shape[0]
        self.shadow=sim_cabinet78.setup(src,self.blank.astype('f'),self.head,self.f,.74)
        atlas=[]
        for tick in range(0,251,50):
            with np.load(bank/f'f{tick}.npz')as p:
                atlas.append((coordinates(p['eye'],p['poses']),p['rgb'],p['z']))
        self.frames,self.rgb,self.dist=(np.concatenate(v)for v in zip(*atlas))
        self.gpu=None
        self.cache={}
        if use_cuda:
            import torch
            assert hashlib.sha256((S/PIN/'spatialrt/_bin/libspatialrt_cuda_sm90.so').read_bytes()).hexdigest().startswith('19b1a5517e')
            sensors=GBufferSplitSpaceSensor(reg,np.zeros((3,self.height,self.width,3),dtype='u1'),
                       np.full((3,self.height,self.width),1e4,'f'),3,exposure_scale=1.,
                       fov_deg=np.degrees(2*np.arctan(self.width/(2*self.f))))
            sensors.v_col[:,0]=(sensors.v_link.float()+1)/64.
            sensors.v_col[:,3]=-1
            self.gpu=sensors
            self.idx=torch.arange(3,dtype=torch.int32,device='cuda:0')
        self.build=time.perf_counter()-start

    def pose(self,body,eye):
        links=mats(body[self.order])
        cams=mats(eye)
        cams[:,:3,:3]=cams[:,:3,:3]@np.array([[0.,0.,-1.],[-1.,0.,0.],[0.,1.,0.]],'f')
        assert np.allclose(cams[0],self.head,atol=1e-5)
        return links,cams

    def background(self,m,e,mode):
        if mode=='baked':head=self.blank
        else:head=self.shadow(m,2).astype('u1')
        bg=np.empty((3,self.height,self.width,3),'u1')
        d=np.empty(bg.shape[:3],'f')
        bg[0]=head
        d[0]=self.z
        for n in (1,2):plate(e[n],self.inv,self.f,head,bg[n],d[n])
        return bg,d

    def visibility(self,m,e,d):
        if self.gpu is None:
            ids=np.full_like(d,-1,dtype='i')
            for n,views in enumerate(coordinates(e,m)):
                for j,tr in enumerate(views):
                    v,t=self.geo[j]
                    vv=v@tr[:3,:3].T+tr[:3,3]
                    vv[:,2]*=-1
                    vv[:,:2]=vv[:,:2]*[self.f,-self.f]/vv[:,2:].clip(.001)+[self.width/2-.5,self.height/2-.5]
                    zbuf(vv,t,d[n],ids[n],j)
            return ids,d,0
        import torch
        from sim_spatial_render import camera,pose
        def gpu(x):return torch.as_tensor(x,dtype=torch.float32,device='cuda:0')
        sensor=self.gpu
        sensor.bg_depth.copy_(gpu(d*100.))
        pos=SplitSpaceSensor.convert_rh_links_to_cuda(gpu(np.repeat(pose(m)[None],3,axis=0)))
        cams=gpu(np.stack([camera(v)for v in e]))
        data=sensor.render(pos,cams,self.idx,True).float().cpu().numpy()
        ids=np.rint(64*data[:,:,:,0]).astype('i')-1
        peak=int(sensor.tile_counts.max().item())
        assert peak<=MAX_TILE_TRIS and ids.min()>=-1 and ids.max()<57,(peak,ids.max())
        return ids,data[:,:,:,3].copy(),peak

    def reset(self,seed,body,eye,rgb):
        links,cams=self.pose(body,eye)
        bg,z=self.background(links,cams,'baked')
        tags,depth,_=self.visibility(links,cams,z)
        transfer=np.concatenate((coordinates(cams,links),self.frames)).astype('f')
        mask=(tags[0]==56).astype('u1')
        region=cv2.erode(mask,np.ones((3,3),'u1'))
        sample=rgb[0][(region if region.any()else mask)>0]
        fallback=np.full((57,3),183,'u1')
        fallback[52:56]=[189,137,90]
        fallback[56]=np.median(sample,0).round().astype('u1') if len(sample)else [38,38,38]
        self.cache[seed]=(transfer,rgb,depth,fallback)

    def render(self,seed,body,eye,mode='dynamic'):
        transfer,rgb,z,fallback=self.cache[seed]
        start=time.perf_counter()
        links,cams=self.pose(body,eye)
        out,d=self.background(links,cams,mode)
        c=time.perf_counter()
        labels,depth,peak=self.visibility(links,cams,d)
        e=time.perf_counter()
        inv=np.linalg.inv(links)
        counts=[]
        for n in range(3):
            rel=(transfer@inv)@cams[n]
            counts.append(paint(out[n],depth[n],labels[n],rel,self.rgb,self.dist,rgb,z,fallback,self.f))
        end=time.perf_counter()
        return out,dict(counts=counts,peak=peak,plate=c-start,depth=e-c,colour=end-e,total=end-start)


def offline(path,backend):
    import sim_loop86 as driver
    path.mkdir()
    camera=Camera(backend=='cuda')
    record=dict(build=camera.build,rows=[])
    print('built',camera.build,flush=True)
    for k in SEEDS:
        with np.load(ROOT/f'loop86/{k}.npz')as snap:
            poses,eyes,times=[snap[key]for key in ['body','eye','step']]
        directory=reference(k)
        first=packet(directory/'input-0000.npz')
        camera.reset(k,poses[0],eyes[0],first)
        if k==53:
            links,views=camera.pose(poses[0],eyes[0])
            with np.load(S/'accel75/detached/f0.npz')as p:
                a,b=float(abs(links-p['poses']).max()),float(abs(views-p['eye']).max())
                print('geometry',a,b,flush=True)
                assert max(a,b)<1e-4
        samples=[]
        for t,p,e in zip(times,poses,eyes):
            live,detail=camera.render(k,p,e)
            actual=packet(directory/f'input-{t:04d}.npz')
            mae=np.mean(np.abs(live.astype('f')-actual),axis=(1,2,3)).tolist()
            record['rows'].append(dict(seed=k,time=int(t),mae=mae,**detail))
            samples.append(live)
            if k in (53,658,929,940) and t in (50,150,200,250,300,600):
                no_shadow=camera.render(k,p,e,'baked')[0]
                trio=np.stack([actual,no_shadow,live])
                tile=np.vstack([np.hstack([i[c]for i in trio])for c in range(3)])
                cv2.imwrite(str(path/f'replay-{k}-{t}.png'),tile[:,:,::-1])
        np.savez(path/f'{k}.npz',predicted=samples)
        print(k,'last MAE',np.round(mae,1),round(detail['total']*1000,2),flush=True)
        save(path/'report.json',record)


if __name__=='__main__':offline(Path(sys.argv[1]),sys.argv[2])
