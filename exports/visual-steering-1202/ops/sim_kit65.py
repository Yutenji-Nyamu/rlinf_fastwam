"""Paired head-camera policy test. Independent physics, native wrists and rewards."""
import time,sys,os,json
from pathlib import Path
import numpy as np
def wait(p,duration=360):
    deadline=time.monotonic()+duration
    while not p.exists():
        if time.monotonic()>deadline or (p.parent/'failed').exists():raise RuntimeError(p.name)
        time.sleep(.07)
def send(path,**kw):
    tmp=path.with_suffix(".part")
    with tmp.open("wb")as f:np.savez(f,**kw)
    tmp.replace(path)
def record(loop):
    from pxr import UsdGeom
    from omni.physx import get_physx_interface
    import omni.usd
    import sim_spatial_capture as capture
    folder=loop.output
    root=folder.parent.parent.parent.parent
    # Read only poses. No new render products, sensor reads or physics steps.
    old=root.parent/'profile58/DE/spatial/worker/usd'
    rank=int(folder.parents[1].name)
    offset=4 if rank==2 else 0
    ids=list(range(offset,offset+4))*2
    first=loop.reset(dict(mode="eval",layout_ids=ids,group_size=1,request_id=2026112911))
    assert first['audit']['layout_ids']==ids
    cm=loop.env.obs_manager.camera_manager
    stage=omni.usd.get_context().get_stage()
    ph=get_physx_interface()
    from sim_layout61 import layout
    groups=[layout(folder/("layout"+str(j)),j) if j>=4 else [] for j in range(8)]
    obs=first["obs"]
    labels=list(obs['task_descriptions'])
    assert labels[:4]==labels[4:]
    for tick in range(0,2000,50):
        cache=UsdGeom.XformCache()
        views=[];world=[];physics=[]
        for j,group in enumerate(groups):
            if j<4:continue
            pos,q=cm.cameras[j][0].get_world_pose(camera_axes='usd')
            views.append(np.r_[capture.array(pos).reshape(3),capture.array(q).reshape(4)])
            world.append([capture.rigid(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(p))) for p in group])
            dyn=[]
            for p in group:
                r=ph.get_rigidbody_transformation(p)
                dyn.append([*r["position"],*r["rotation"]] if r['ret_val'] else [np.nan]*7)
            physics.append(dyn)
        send(folder/f"input{tick}.npz",main=obs["main_images"],wrists=obs['wrist_images'],state=obs["states"],
             labels=np.array(labels,dtype=str),view=views,**{f'world{n+4}':v for n,v in enumerate(world)},**{f'physics{n+4}':v for n,v in enumerate(physics)})
        act=folder/f'act{tick}.npy'
        wait(act)
        actions=np.load(act)
        assert actions.shape==(8,50,14) and np.isfinite(actions).all()
        result=loop.step(dict(mode="eval",actions=actions,capture_every_action=False))
        obs=result['obs']
        print('paired',tick+50,result.get('counts'),result.get('success'),flush=True)
        if loop.wave_recorded:break
    assert loop.wave_recorded
    (folder/'done').touch()
    return False
if __name__ == "__main__":
    config = json.loads(Path(os.environ["DOJO_GRPO_NATIVE_CONFIG"]).read_bytes())
    if config["gpu"] not in (5,6) or os.environ.get("DOJO_PRIVATE_GPU_VIEW") != config["device_view"]["uuid"]:
        raise RuntimeError("Wrong private GPU binding")
    sys.path.append(str(Path(__file__).parent))
    import native_entry
    def logged(loop):
        try:
            return record(loop)
        except Exception:
            import traceback
            (loop.output/"failed").touch()
            (loop.output/"record-error.txt").write_text(traceback.format_exc())
            raise
    native_entry.NativeLoop.serve = logged
    native_entry.main()
