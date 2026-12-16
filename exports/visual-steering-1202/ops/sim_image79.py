"""Isolated native / RoboScope profiling for a fixed drawer survey.

Four rendering choices share the same camera settings and material decoder.
Only fixed pose packets are read. No other trajectory can supply any pixel.
"""
from pathlib import Path
import os, sys, time, json, gc, hashlib
import numpy as np
from sim_cpu79 import save
from size_runtime import EVALUATION

NAMES=('head_camera','left_camera','right_camera')
BASE='cabinet-placement75-route-only-44500-cabinet-train-origin192-v1'


def device():
    manifest=json.loads(Path(os.environ['RLINF_OPENDW_GPU_SCOPE_MANIFEST']).read_bytes())
    card=int(os.environ['CUDA_VISIBLE_DEVICES'])
    assert card in (5,6) and card==int(manifest['physical_gpu'])
    assert os.environ.get('LD_PRELOAD')==manifest['marker_path']
    return card


def roboscope():
    import roboscope_robotwin_render as scope
    assert hashlib.sha256(Path(scope.__file__).read_bytes()).hexdigest()=='1ba1f995cf8509718c2324906a633669aaf8a72ab8ce7b02db533ef587eeea4b'
    import importlib
    camera=importlib.import_module("robotwin.envs.camera.camera")
    sys.modules['envs.camera.camera']=camera
    return scope


class Scene:
    """A single projector at identical calibration. Only exact asset matches may use 'same'."""
    def __init__(self,scope,mode):
        self.shared=scope.Realizer()
        self.scope=scope
        self.mode=mode
        self.cur=None
        self.events=None

    def assign(self,spec):
        import sapien
        events=spec['events']
        if self.cur is not None and self.mode!='fresh':
            if events==self.events:
                return self.cur,'same'
            if self.mode=='swap' and self.events[:-1]==events[:-1] and events[-1]['kind']==self.events[-1]['kind']=='entity':
                info=events[-1]
                other=sapien.Entity()
                other.name=info['name']
                other.add_component(self.shared.decode(info['body']))
                index=info['index']
                assert index==len(self.cur.entities)-1
                self.cur.scene.remove_entity(self.cur.entities[index])
                self.cur.scene.add_entity(other)
                self.cur.entities[index]=other
                self.events=events
                return self.cur,'swap'
        self.release()
        self.cur=self.scope.EpisodeScene(spec,self.shared)
        self.events=events
        return self.cur,'new'

    def release(self):
        if self.cur is not None:
            self.cur.close()
            self.cur=None
            gc.collect()


def setup(sapien):
    # Use the official display configuration, including denoising.
    sapien.render.set_global_config(max_num_materials=50000,max_num_textures=50000)
    sapien.render.set_camera_shader_dir("rt")
    sapien.render.set_ray_tracing_samples_per_pixel(32)
    sapien.render.set_ray_tracing_path_depth(8)
    sapien.render.set_ray_tracing_denoiser("oidn")
    engine=sapien.Engine()
    renderer=sapien.SapienRenderer()
    engine.set_renderer(renderer)
    return engine,renderer


def replay(dest,source,mode,seeds,limit):
    card=device()
    tick=time.monotonic()
    scope=roboscope()
    import sapien
    engine,renderer=setup(sapien)
    scene=Scene(scope,mode)
    report=dict(card=card,init=time.monotonic()-tick,mode=mode,runs=[])
    dest.mkdir(parents=True)
    for ii,seed in enumerate(seeds):
        folder=source/str(seed)
        tape=EVALUATION/BASE/'formal/A'/f'seed-{seed}'
        spec=json.loads((folder/'events.json').read_bytes())
        with np.load(folder/'frames.npz')as z:
            bodies,cameras,steps=(z[k][:limit]for k in ('bodies','cameras','steps'))
        start=time.monotonic()
        canvas,action=scene.assign(spec)
        took=time.monotonic()-start
        rec=dict(seed=seed,asset=spec['events'][-1]['name'],action=action,prepare=took,frames=[])
        assert set(canvas.camera_names)==set(NAMES)
        order=[NAMES.index(n)for n in canvas.camera_names]
        for step,b,c in zip(steps,bodies,cameras,strict=True):
            t=time.monotonic()
            rgb,meta=canvas.render(b,c[order])
            arr=np.stack([rgb[k]for k in NAMES])
            elapsed=time.monotonic()-t
            with np.load(tape/f'input-{step:04d}.npz')as data:
                ref=np.stack([data['head'],*data['wrists']])
            assert ref.shape==arr.shape and arr.dtype==ref.dtype==np.uint8
            e=np.abs(ref.astype(np.int16)-arr)
            rec['frames'].append(dict(step=int(step),render=elapsed,mae=e.mean(axis=(1,2,3)).tolist(),
                peak=e.max(axis=(1,2,3)).tolist(),fraction=(e>0).mean(axis=(1,2,3)).tolist(),
                frame_digest=hashlib.sha256(arr).hexdigest()))
            np.save(dest/f'rgb-{ii}-{step}.npy',arr,allow_pickle=False)
        report['runs'].append(rec)
        save(dest/'results.json',report)
        print(ii,seed,action,round(took,3),round(rec['frames'][0]['render'],3),
              np.round(np.mean([r['mae']for r in rec['frames']],axis=0),3),flush=True)
        del canvas
    scene.release()
    report['total']=time.monotonic()-tick
    save(dest/'results.json',report)


if __name__=='__main__':
    out,source,mode,limit,*ids=sys.argv[1:]
    assert mode in ('fresh','same','swap')
    replay(Path(out),Path(source),mode,list(map(int,ids)),int(limit))
