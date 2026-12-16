"""Wall-time decomposition of native drawer renders without changing camera order or settings."""
import sys,time,json
from pathlib import Path
from contextlib import contextmanager
import numpy as np
import sim_image79 as image
from sim_cpu79 import save


@contextmanager
def event(label,counts):
    t=time.perf_counter()
    try:
        yield
    finally:
        counts[label]=counts.get(label,0.)+time.perf_counter()-t


class Clock:
    def __init__(self,obj,book,prefix,targets):
        self.obj,self.book,self.prefix,self.targets=obj,book,prefix,targets

    def __getattr__(self,key):
        fn=getattr(self.obj,key)
        if key not in self.targets:
            return fn
        def call(*args,**kwargs):
            with event(self.prefix+key,self.book):
                return fn(*args,**kwargs)
        return call


class Scenes(image.Scene):
    def assign(self,spec):
        canvas,action=super().assign(spec)
        if action=='new':
            cams=canvas.cameras
            self.book={}
            def cam(obj,name):
                return Clock(obj,self.book,name+'.',('take_picture','get_picture'))
            cams.left_camera=cam(cams.left_camera,'left')
            cams.right_camera=cam(cams.right_camera,'right')
            cams.static_camera_list=[cam(x,n)for x,n in zip(cams.static_camera_list,cams.static_camera_name)]
            canvas.scene=Clock(canvas.scene,self.book,'scene.',('update_render',))
        return canvas,action


def survey(src,ids):
    import sapien
    result={}
    ent=sapien.Entity()
    for kind in ('bodies','cameras'):
        count=changed=0
        error=0.
        for i in ids:
            with np.load(src/str(i)/'frames.npz')as frames:
                for r in frames[kind].reshape(-1,7):
                    ent.pose=sapien.Pose(r[:3],r[3:])
                    v=np.r_[ent.pose.p,ent.pose.q]
                    count+=1
                    changed+=int(not np.array_equal(r,v))
                    error=max(error,float(abs(v-r).max()))
        result[kind]=dict(count=count,changed=changed,max_abs=error)
    return result


def replay(dest,src,mode,limit,ids):
    from unittest.mock import patch
    times=[]
    scope=image.roboscope()
    original=scope.EpisodeScene.render
    def timed(scene,*args):
        book=scene.scene.book
        book.clear()
        with event('wall',book):
            out=original(scene,*args)
        times.append(dict(book))
        return out
    with patch.object(image,'Scene',Scenes),patch.object(scope.EpisodeScene,'render',timed):
        image.replay(dest,src,mode,ids,limit)
    data=json.loads((dest/'results.json').read_bytes())
    for shot,t in zip((f for r in data['runs']for f in r['frames']),times,strict=True):
        shot['times']=t
    save(dest/'profile.json',data)


if __name__=='__main__':
    dest,src,mode,limit,*ids=sys.argv[1:]
    if mode=='poses':
        print(survey(Path(src),sorted(int(p.name)for p in Path(src).iterdir()if p.name.isdecimal())))
    else:
        image.device()
        assert mode in ('fresh','same','swap')
        replay(Path(dest),Path(src),mode,int(limit),list(map(int,ids)))
