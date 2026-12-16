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
    seed=53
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
    meshes={};links=[];views=[];names=[];seen=set()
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
    meta=dict(seed=seed,links=names,setup=setup,ticks=[],cameras=SIDES)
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
    # End of all physical steps. Emulate a render-only service in the same
    # layout using qpos/poses only. Never use its state for physics or scoring.
    try:
        for i in (3,1,5,0,4,2):
            qpos,pos,truth=packets[i]
            start=time.perf_counter()
            for entity,q in zip(art,qpos):
                entity.set_qpos(q)
            item.set_pose(pos)
            obs,_=ep.observe()
            replay=np.stack([obs["views"][name]["rgb"] for name in ("head","left_wrist","right_wrist")])
            ms=(time.perf_counter()-start)*1000
            np.save(out/f"shared-{i}.npy",replay)
            diff=abs(replay.astype('f')-truth)
            meta["ticks"][i].update(service_ms=ms,service_mae=diff.mean(axis=(1,2,3)).tolist(),service_max=float(diff.max()))
            print("resident",i,round(ms,2),float(diff.mean()),flush=True)
        (out/"capture.json").write_text(json.dumps(meta,indent=2))
    except Exception:
        import traceback
        traceback.print_exc()
    if os.getenv("RT_STATIC75")=="1":
        # Disposable renderer after the episode. No visual is detached during a physical step.
        first=None; report=[]
        components=[(part.entity,part) for part,_ in views]
        for entity,component in components:entity.remove_component(component)
        for i,(qpos,pose,_) in enumerate(packets):
            for art_body,q in zip(art,qpos):art_body.set_qpos(q)
            item.set_pose(pose)
            task.scene.update_render()
            head=cameras[0]
            head.take_picture()
            now=picture(head);z=depth(head)
            if first is None:
                first=now.copy();firstz=z.copy()
                np.savez(out/"fixed-plate.npz",rgb=first,z=firstz)
            with np.load(out/f'f{i*50}.npz')as archive:
                invisible=archive["blank"][0]
                oldz=archive["empty_z"][0]
                subject=archive["rgb"][0]
                valid=(abs(archive["z"][0]-z)<.001)&(z<99)
                report.append(dict(step=i*50,links=len(components),
                    drift=float(abs(now.astype('f')-first).mean()),
                    depth_moved=float((abs(z-firstz)>.001).mean()),
                    depth_vs_hidden=float((abs(z-oldz)>.001).mean()),
                    hidden_vs_detached=float(abs(now.astype('f')-invisible).mean()),
                    fixed_error_on_exposed=float(abs(first.astype('f')-subject)[valid].mean()),
                    hidden_error_on_exposed=float(abs(invisible.astype('f')-subject)[valid].mean())))
            np.save(out/f"detached-{i*50}.npy",now)
        (out/"plate75.json").write_text(json.dumps(report,indent=2))
    try:ep.env.offload(clear_cache=True)
    finally:os._exit(0)

def render(out):
    import torch
    import sim_surface as surf
    from sim_spatial_render import camera,pose,benchmark,remap,metrics
    from spatialrt.ops.splitspace import DynamicMeshRegistry,SplitSpaceSensor,GBufferSplitSpaceSensor,MAX_TILE_TRIS
    from spatialrt.adapters.robolab import _decimate_single_group
    sys.path.append(str(Path(__file__).resolve().parents[4]/'ops'))
    from sim_deghost import remove_ghosts
    begin=time.perf_counter()
    info=load(out/'capture.json')
    geo=dict(np.load(out/'geo.npz'))
    fs=[dict(np.load(out/f'f{j["step"]}.npz')) for j in info["ticks"]]
    def stack(k):return np.stack([x[k] for x in fs])
    m=stack("poses")
    p=SplitSpaceSensor.convert_rh_links_to_cuda(torch.tensor(np.stack([pose(y)for y in m]),device='cuda',dtype=torch.float32))
    links=info['links'];reg=DynamicMeshRegistry()
    for j,name in enumerate(links):
        v,t,c=(geo[f"{k}{j}"] for k in "vfc")
        if "--high" not in sys.argv and len(t)>1700:
            v,t,c,_,_=_decimate_single_group(v,t,c,np.full(len(v),.4,dtype="f"),None,1700)
        geo[f'v{j}']=v;geo[f'c{j}']=c
        reg.add_link_mesh(v,t,vertex_colors_rgb=c,name=name)
    print('geometry',len(links),flush=True)
    outputs={};report={}
    for idx,side in enumerate(SIDES):
        truth=stack('rgb')[:,idx]
        plate=stack('blank')[:,idx].copy()
        z=stack('empty_z')[:,idx].copy()
        anchor=stack('z')[:,idx]
        view=stack('eye')[:,idx]
        if not idx:plate[:]=plate[0];z[:]=z[0]
        N,H,W,_=truth.shape
        real=abs(truth.astype('f')-plate).max(-1)>20
        K=fs[0]["K"][idx]
        f=float(K[0,0])
        cams=torch.tensor(np.stack([camera(x)for x in view]),device="cuda",dtype=torch.float32)
        ix=torch.arange(N,device="cuda",dtype=torch.int32)
        depth=np.where((z>.01)&np.isfinite(z),100*z,1.e4).astype('f')
        live=GBufferSplitSpaceSensor(reg,plate,depth,N,fov_deg=float(np.degrees(2*np.arctan(W/(2*f)))),exposure_scale=1.)
        rgb=lambda:live.render(p,cams,ix,False)
        raw=rgb().cpu().numpy().copy()
        native_z=anchor[0]
        cols=[]
        for j,name in enumerate(links):
            v,c=geo[f'v{j}'],geo[f'c{j}']
            if "--colour" in sys.argv:
                # Plain white RGB in SAPIEN often names a texture, not its content.
                # Fill unseen vertices from a constant per material family, then
                # prefer views of this specific surface in the calibration packet.
                color=[.78,.54,.32] if name.startswith("link_") else ([.105,.095,.095] if "mouse" in name or any(x in name for x in ("link6-","link7-","link8-")) else [.82,.81,.81])
                mapped=np.tile(np.array(color,dtype="f"),(len(v),1))
                for k in [t for t in range(3) if t!=idx]+[idx]:
                    g=fs[0]
                    new,n=remap(v,m[0,j],g["eye"][k],g["K"][k,0,0],g["rgb"][k],g["z"][k],g["blank"][k],mapped)
                    if n>=20:mapped=new
            else:
                mapped,n=remap(v,m[0,j],view[0],f,truth[0],native_z,plate[0],c)
            cols.append(mapped)
        live.v_col[:,:3].copy_(torch.as_tensor(np.vstack(cols)))
        live.v_col[:,3]=-1.
        painted=rgb().cpu().numpy().copy()
        results=dict(K=K.tolist(),shape=list(truth.shape),triangles=live.T,overflow_tiles=int((live.tile_counts>MAX_TILE_TRIS).sum()),elapsed=time.perf_counter()-begin,raw1_ms=benchmark(lambda:live.render(p[1:2],cams[1:2],ix[1:2],False)))
        plates=[{f"z{idx}":d}for d in z];repeats=[{f"z{idx}":d}for d in anchor]
        temp={}
        surf.test(reg,side,idx,plate,plates,repeats,view,m,f,p,cams,ix,live,truth,real,temp,results,metrics,benchmark,only_warp=True)
        warp=temp[side+"_warp"]
        clean=remove_ghosts(truth[0],warp[0],warp,plate[0],plate[0])["feather"] if idx==0 else warp
        for key,data in [("native",truth),("repeat",stack("repeat")[:,idx]),("raw",raw),("paint",painted),("warp",warp),("clean",clean)]:
            outputs[side+"_"+key]=data
            results[key]=metrics(data,truth,real)
        if (out/'shared-5.npy').exists():
            outputs[side+'_service']=np.stack([np.load(out/f"shared-{i}.npy")[idx] for i in range(N)])
        report[side]=results
        print(side,results["shape"],results["overflow_tiles"],[round(results[k]['mae'],2)for k in ("raw","paint","warp","clean","repeat")],flush=True)
    tag="fine" if "--high" in sys.argv else "compact"
    (out/(tag+".json")).write_text(json.dumps(report,indent=2))
    np.savez(out/(tag+".npz"),**outputs)

def predict(out):
    from sim_trial_twin import SRC
    from size_runtime import setting
    from size_policy_service import SizePolicy,batched_pi05
    seed=load(out/'capture.json')["seed"]
    source=SRC/f"seed-{seed}"
    init=load(source/"initial.json")
    svc=SizePolicy(Path(init["checkpoint"]),Path(setting("--pi05-rlinf-repo")),0,8,0,out/"inference.jsonl")
    ticks=[json.loads(l)for l in (source/'chunks.jsonl').read_text().splitlines()][1:6]
    states=[dict(np.load(source/f'input-{t["start"]:04}.npz')) for t in ticks]
    try:
        for tag in ["compact","fine"]:
            if not (out/(tag+".npz")).is_file():continue
            frames=dict(np.load(out/(tag+".npz")));stats={}
            def call(h,w):
                req=[]
                for i,(t,row)in enumerate(zip(ticks,states),1):
                    head=frames["head_"+h][i]
                    wrists=np.stack([frames[k+"_"+w][i]for k in SIDES[1:]])
                    assert head.shape==row["model_head"].shape and wrists.shape==row["wrists"].shape
                    req.append(dict(main_images=head[None],wrist_images=wrists[None],extra_view_images=None,states=row["state"][None],task_descriptions=[init["goal"]],**{batched_pi05.REQUEST_KEY:dict(seed=seed,call=i+1,noise_seed=t["noise_seed"])}))
                return np.stack([r["action"]for r in svc._predict_group(req)])
            baseline=call("native","native")
            for mode in ["native","repeat","raw","paint","warp","clean","service"]:
                if 'head_'+mode not in frames:continue
                for a,b in [(mode,"native"),("native",mode),(mode,mode)]:
                    if a+"_"+b in stats:continue
                    diff=call(a,b)-baseline
                    err=np.rad2deg(diff[:,:,[0,1,2,3,4,5,7,8,9,10,11,12]])
                    stats[a+"_"+b]=dict(arm=float(np.mean(err**2)**.5),per=(np.mean(err**2,(1,2))**.5).tolist(),gripper=float(abs(diff[:,:,[6,13]]).mean()))
            (out/(tag+"-actions.json")).write_text(json.dumps(stats,indent=2))
            print(tag,{k:round(v['arm'],3)for k,v in stats.items()},flush=True)
    finally:svc.batches.close()

if __name__=="__main__":
    {"capture":capture,"render":render,"predict":predict}[sys.argv[1]](Path(sys.argv[2]))
