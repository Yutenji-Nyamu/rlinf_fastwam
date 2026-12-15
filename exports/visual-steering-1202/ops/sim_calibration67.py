"""RoboTwin SAPIEN -> SpatialRT. Isolated H50 replay, no control by the new renderer."""
from pathlib import Path
import json, sys, os, time
import numpy as np
SIDES=("head","left","right")
def load(p):return json.loads(p.read_bytes())

def capture(out):
    from types import SimpleNamespace
    import sapien
    import size_eval_episode as sensor
    from size_solver_cache import enable_if_verified
    from sim_trial_twin import SRC,BANK
    from size_runtime import B
    enable_if_verified(B/"size-ranking-1207/solver-cache-verified.json")
    sensor.Pi05VLAClient.validate_contract=lambda self:None
    seed=0
    ref=SRC/f'seed-{seed}'
    init=load(ref/"initial.json")
    args=SimpleNamespace(output=out,condition="A",instruction_manifest=BANK,policy_endpoint="http://127.0.0.1:1",screened_reset=True,checkpoint=init["checkpoint"])
    start=time.perf_counter()
    ep=sensor.Episode(args,seed)
    task=ep.task
    setup=time.perf_counter()-start
    print("initialized",setup,flush=True)
    cam=task.cameras
    cameras=(cam.static_camera_list[cam.static_camera_name.index("head_camera")],cam.left_camera,cam.right_camera)
    uid=lambda a:a.per_scene_id
    art=[task.robot.left_entity,task.robot.right_entity,task.cabinet.actor]
    bodies=[]
    for rig in art:
        if hasattr(rig,'get_links'):
            bodies.extend(l.entity for l in rig.get_links())
    item=getattr(task.object,"actor",task.object)
    bodies.append(item)
    materials=[];meshes={};links=[];views=[];names=[];seen=set()
    for actor in bodies:
        if uid(actor) in seen:continue
        seen.add(uid(actor))
        v=[];f=[];c=[];count=0
        for part in actor.components:
            if not isinstance(part,sapien.render.RenderBodyComponent):continue
            if part.visibility==0:continue
            views.append((part,part.visibility))
            for shape in part.render_shapes:
                local=shape.local_pose.to_transformation_matrix()
                for face in getattr(shape,'parts',[shape]):
                    if not hasattr(face,"vertices"):continue
                    arr=np.asarray(face.vertices,dtype=np.float32).reshape(-1,3)
                    tri=np.asarray(face.triangles,dtype=np.int32).reshape(-1,3)
                    if not len(tri):continue
                    arr=arr*np.asarray(getattr(shape,'scale',1.))
                    col=np.array(face.material.base_color)[:3]
                    try:
                        materials.append(dict(link=len(links),part=actor.name,verts=len(arr),
                            uv=len(getattr(face,"uvs",[])),normals=len(getattr(face,"normals",[])),
                            textured=getattr(face.material,"base_color_texture",None) is not None))
                    except Exception as exc: materials.append(dict(error=str(exc)))
                    v.append(arr@local[:3,:3].T+local[:3,3])
                    f.append(tri+count)
                    c.append(np.broadcast_to(np.clip(col,0,1)**(1/2.2),arr.shape))
                    count+=len(arr)
        if count:
            i=len(links)
            meshes.update({f'v{i}':np.vstack(v).astype('f'),f'c{i}':np.vstack(c).astype('f'),f'f{i}':np.vstack(f)})
            links.append(actor);names.append(actor.name+'-'+str(i))
    print("links",names,flush=True)
    assert len(links)>10
    np.savez(out/"geo.npz",**meshes)
    gold=np.load(ref/"scorer.npz")["step_xyz_tcp_grip_qpos"]
    meta=dict(seed=seed,links=names,materials=materials,setup=setup,ticks=[],cameras=SIDES)
    def picture(c):
        return np.clip(c.get_picture("Color")[...,:3]*255,0,255).astype("uint8")
    def depth(c):
        a=-c.get_picture("Position")[...,2].copy()
        return np.where((a>0)&np.isfinite(a),a,100.)
    packets=[]
    err=0.
    for step in range(0,251,50):
        row=np.load(ref/f"input-{step:04}.npz")
        t_obs=time.perf_counter()
        obs,_=ep.observe()
        native_obs_ms=(time.perf_counter()-t_obs)*1000
        rgb=np.stack([obs["views"][cam]["rgb"] for cam in ("head","left_wrist","right_wrist")])
        packets.append(([ent.get_qpos().copy() for ent in art],item.get_pose(),rgb))
        target=np.concatenate([row["model_head"][None],row["wrists"]])
        print("step",step,rgb.shape,target.shape,err,flush=True)
        delta=float(abs(target.astype('f')-rgb).mean()) if rgb.shape==target.shape else None
        state=dict(rgb=rgb,target=target,poses=np.stack([a.pose.to_transformation_matrix() for a in links]),
                   K=np.stack([c.get_intrinsic_matrix()for c in cameras]),eye=np.stack([c.get_model_matrix()for c in cameras]),
                   z=np.stack([depth(c)for c in cameras]))
        before=time.perf_counter()
        for c in cameras:c.take_picture()
        state['repeat']=np.stack([picture(c)for c in cameras])
        native_ms=(time.perf_counter()-before)*1000
        for obj,_ in views:obj.visibility=0.
        task.scene.update_render()
        for c in cameras:c.take_picture()
        state["blank"]=np.stack([picture(c)for c in cameras])
        state["empty_z"]=np.stack([depth(c)for c in cameras])
        for obj,value in views:obj.visibility=value
        task.scene.update_render()
        np.savez(out/f'f{step}.npz',**state)
        meta["ticks"].append(dict(step=step,obs_ms=native_obs_ms,repeat_ms=native_ms,err=err,original_rgb_mae=delta))
        if step==250:break
        for i,a in enumerate(row["actions"]):
            task.take_action(a.astype(np.float64),action_type="qpos")
            r=ep.env._robot_state(ep.sub)
            actual=np.r_[sensor.points(task).ravel(),r["left_tcp_pose"][:3],r["right_tcp_pose"][:3],r["left_gripper"],r["right_gripper"],r["qpos_target14"]]
            err=max(err,float(abs(actual-gold[step+i,1:]).max()))
    (out/"capture.json").write_text(json.dumps(meta,indent=2))
    ep.env.offload(clear_cache=True)
if __name__=="__main__":
    out=Path(sys.argv[1])
    out.mkdir(exist_ok=True)
    if '--child' in sys.argv:
        capture(out)
    else:
        # Keep the action replay available when the optional Vulkan calibration cannot initialize.
        import subprocess
        status=subprocess.run([sys.executable,'-Bu',__file__,str(out),'--child']).returncode
        (out/'return.json').write_text(json.dumps(dict(returncode=status)))
